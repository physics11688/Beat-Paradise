"""Make one shard of the catalog with ACE Music and push each finished song to the output branch.

    python research/acemusic/ci_batch.py --shard 0 --of 20 --output OUTPUT_CHECKOUT [--only 3,17]

Used by .github/workflows/ace-remake.yml. Songs (research/acemusic/songs100.json) are spread over
the shards by length. For each song up to --tries seeds are tried. A try is rejected when
game_ace.convert() rejects it: bars that do not add up, no melody found in the audio, too few
bars, or too many bars without melody. A song is skipped when the time left is too short.
A finished song is committed to OUTPUT/songs/NNN-slug/ (mp3, stages.json, tracks.json,
score.abc, meta.json) and pushed at once, so a job that runs out of time keeps what it made.
"""
import argparse, json, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from game_ace import convert  # noqa: E402

SECONDS_PER_AUDIO_SECOND = 23.0  # measured: 64 s of audio in about 24 min on 4 cores


def shard_of(songs, n):
    """Greedy by length, longest first, so the shards finish together."""
    load, out = [0.0] * n, [[] for _ in range(n)]
    for s in sorted(songs, key=lambda s: (-s["seconds"], s["id"])):
        k = min(range(n), key=lambda i: (load[i], i))
        load[k] += s["seconds"]
        out[k].append(s)
    return [sorted(o, key=lambda s: s["id"]) for o in out]


def git(output, *args, check=True):
    return subprocess.run(["git", "-C", str(output), *args], check=check, capture_output=True, text=True)


def push(output, message):
    git(output, "add", "-A")
    git(output, "commit", "-q", "-m", message)
    for attempt in range(8):
        if git(output, "pull", "-q", "--rebase", "origin", "ace-remake-output", check=False).returncode == 0 and \
                git(output, "push", "-q", "origin", "HEAD:ace-remake-output", check=False).returncode == 0:
            return
        time.sleep(5 + random.random() * 10 * (attempt + 1))
    raise RuntimeError("push failed")


def generate(song, seed, ace, models, runs):
    if runs.exists():
        shutil.rmtree(runs)
    runs.mkdir(parents=True)
    env = dict(os.environ, ACEMUSIC_CPP_DIR=str(ace / "src/cpp/build"), ACEMUSIC_THREADS=str(os.cpu_count()))
    cmd = [str(ace / ".venv/bin/python"), "-m", "acemusic.generate", "--models", str(models), "--backend", "cpp",
           "--bits", "8", "--caption", song["caption"], "--duration", str(song["seconds"]), "--seed", str(seed),
           "--abc", "--whole-song", "--quiet", "--out", str(runs)]
    r = subprocess.run(cmd, cwd=ace, env=env, capture_output=True, text=True, timeout=song["seconds"] * 60)
    dirs = [d for d in runs.iterdir() if d.is_dir()]
    if r.returncode or not dirs or not (dirs[0] / "music.wav").exists():
        tail = (r.stdout + r.stderr)[-1500:]
        raise ValueError(f"generate failed ({r.returncode}): {tail}")
    return dirs[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--of", type=int, required=True)
    ap.add_argument("--only", default="", help="comma-separated song ids; empty for all")
    ap.add_argument("--output", type=Path, required=True, help="checkout of the ace-remake-output branch")
    ap.add_argument("--ace", type=Path, default=Path("ace").resolve())
    ap.add_argument("--models", type=Path, default=Path("ace-models").resolve())
    ap.add_argument("--work", type=Path, default=Path("/tmp/ace-work"))
    ap.add_argument("--budget-min", type=float, default=320)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=0, help="added to every seed, so a rerun tries new ones")
    a = ap.parse_args()
    start = time.time()
    songs = json.loads((HERE / "songs100.json").read_text(encoding="utf-8"))
    only = {int(x) for x in a.only.split(",") if x.strip()}
    if only:
        songs = [s for s in songs if s["id"] in only]
    mine = shard_of(songs, a.of)[a.shard]
    rate = SECONDS_PER_AUDIO_SECOND
    log = []
    print(f"shard {a.shard}/{a.of}: {[s['id'] for s in mine]}", flush=True)
    for song in mine:
        folder = a.output / "songs" / f"{song['id']:03d}-{re.sub(r'[^a-z0-9]+', '-', song['title'].lower()).strip('-')}"
        if (folder / "meta.json").exists():
            print(f"#{song['id']} already made", flush=True)
            continue
        made = None
        for t in range(a.tries):
            left = a.budget_min * 60 - (time.time() - start)
            need = song["seconds"] * rate * 1.15
            if left < need:
                log.append(dict(id=song["id"], result="no time", left_min=round(left / 60)))
                print(f"#{song['id']} skipped: {left / 60:.0f} min left, needs about {need / 60:.0f}", flush=True)
                break
            seed = song["id"] * 100 + a.seed_offset + t
            t0 = time.time()
            try:
                run = generate(song, seed, a.ace, a.models, a.work / "runs")
                gen_s = time.time() - t0
                rate = max(rate * 0.5 + gen_s / song["seconds"] * 0.5, 10.0)
                tmp = a.work / "song"
                if tmp.exists():
                    shutil.rmtree(tmp)
                desc = f"AI作曲（ACE Music）· {song['label']}"
                stages, tracks, mp3, report = convert(run, song["title"], tmp, genre=song["genre"], desc=desc,
                                                      icon=song["icon"])
            except Exception as e:  # a rejected try: log it and try the next seed
                msg = str(e)[-600:]
                log.append(dict(id=song["id"], seed=seed, result="rejected", reason=msg))
                print(f"#{song['id']} seed {seed} rejected after {(time.time() - t0) / 60:.0f} min: {msg}", flush=True)
                continue
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy(mp3, folder / mp3.name)
            shutil.copy(run / "score.abc", folder / "score.abc")
            (folder / "stages.json").write_text(json.dumps(stages, ensure_ascii=False), encoding="utf-8")
            (folder / "tracks.json").write_text(json.dumps(tracks, ensure_ascii=False, indent=1), encoding="utf-8")
            meta = dict(song=song, seed=seed, try_=t + 1, generate_seconds=round(gen_s), report=report)
            (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            push(a.output, f"ACE remake #{song['id']} {song['title']} (seed {seed})")
            made = report
            log.append(dict(id=song["id"], seed=seed, result="made", minutes=round(gen_s / 60, 1)))
            print(f"#{song['id']} {song['title']}: made in {gen_s / 60:.0f} min, {report['bars']} bars at "
                  f"{report['bpm']} BPM, salience {report['salience']}", flush=True)
            break
        if made is None and not any(x["id"] == song["id"] and x["result"] == "no time" for x in log):
            log.append(dict(id=song["id"], result="failed"))
    print(json.dumps(log, ensure_ascii=False, indent=1))
    logs = a.output / "logs"
    logs.mkdir(exist_ok=True)
    (logs / f"shard-{a.shard:02d}-{int(start)}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    push(a.output, f"ACE remake shard {a.shard} log")


if __name__ == "__main__":
    main()
