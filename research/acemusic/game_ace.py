"""Turn an ACE Music V1 Flash run (music.wav + the ABC score it wrote) into Beat-Paradise stages.

    python research/acemusic/game_ace.py RUN_DIR --title "Title" --out OUT [--bars 32] [--install DOCS]

ACE writes the score first, then sings/plays it at the score's tempo. This script:
  1. takes the last ABC text from RUN_DIR/events.jsonl (or RUN_DIR/score.abc);
  2. finds where score bar 1 falls in the audio: on a strict grid at the score tempo,
     the offset where the lead's notes are most salient in a constant-Q spectrum
     (coarse sixteenth steps, then 5 ms steps);
  3. shifts the audio so bar 1's downbeat is at 0 s (silence is added when bar 1 starts
     before the recording), keeps --bars bars plus a short fade, peak 0.85;
  4. charts the lead (the "Ins" voice, else "Vocal") per bar, quantized to sixteenths:
     Easy taps beats 1 and 3, Normal every beat, Hard every note.
Needs numpy and librosa. Research only; see research/acemusic/README.md for the licence.
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jpop"))
sys.path.insert(0, str(HERE))
from abc_score import parse, tempo  # noqa: E402
from game_song import stage_bars, check, install, probe, slug, onsets, LEVELS, TAIL  # noqa: E402

SOURCE = "ai-acemusic"


def score_text(run):
    p = run / "score.abc"
    if p.exists():
        return p.read_text(encoding="utf-8")
    best = ""
    for line in open(run / "events.jsonl", encoding="utf-8"):
        e = json.loads(line)
        if e.get("event") == "abc" and len(e.get("text", "")) >= len(best):
            best = e["text"]
    if not best:
        raise SystemExit("no score in this run (generate with --abc)")
    p.write_text(best, encoding="utf-8")
    return best


def lead_voice(s):
    for v in ("Ins", "Vocal"):
        if any(n[2] is not None for n in s["voices"].get(v, [])):
            return [n for n in s["voices"][v] if n[2] is not None]
    raise SystemExit("score has no melody")


def find_offset(y, sr, mel, bpm):
    """Time (s) of score position 0 in the audio, by lead-pitch salience."""
    import librosa
    hop = 256
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C3"), n_bins=60))
    tt = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)
    t32 = 60 / bpm / 8

    def sal(off):
        hits = []
        for st, ln, p in mel:
            a, b = off + st * t32, off + (st + min(ln, 8)) * t32
            k = p - 48
            if a < 0 or b > tt[-1] or not 0 <= k < 60:
                continue
            seg = C[:, (tt >= a) & (tt < b)]
            if seg.size:
                v = seg.mean(1)
                hits.append(v[k] / (v.mean() + 1e-9))
        return (np.mean(hits) if len(hits) >= 16 else 0.), len(hits)

    beat = 60 / bpm
    coarse = [(sal(o)[0], o) for o in np.arange(-16 * beat, 16 * beat, beat / 4)]
    s0, o0 = max(coarse)
    fine = [(sal(o)[0], o) for o in np.arange(o0 - beat / 4, o0 + beat / 4, 0.005)]
    s1, o1 = max(fine)
    return o1, s1, float(np.median([c[0] for c in coarse]))


def bar_melody(mel, bars):
    """[[pitch, beat_in_bar, length_beats], ...] per bar; one note per sixteenth onset."""
    by = {}
    for st, ln, p in mel:
        q = int(round(st / 2))  # 32nds -> sixteenths
        if q < bars * 16 and (q not in by or p > by[q][0]):
            by[q] = (p, max(1, int(round(ln / 2))))
    keys = sorted(by)
    out = [[] for _ in range(bars)]
    for i, q in enumerate(keys):
        p, d = by[q]
        end = (q // 16 + 1) * 16
        nxt = keys[i + 1] if i + 1 < len(keys) else end
        d = max(1, min(d, nxt - q, end - q))
        out[q // 16].append([p, (q % 16) / 4, d / 4])
    return out


def level_melody(melody, level):
    keep = LEVELS[level][2]
    return [[n for n in bar if keep(n[1])] or bar[:1] for bar in melody]


def render(wav, mp3, offset, seconds):
    """Shift so score time 0 is at 0 s, trim to the chart plus a fade, normalise the peak."""
    pre = f"adelay={int(round(-offset * 1000))}:all=1," if offset < 0 else ""
    start = f"-ss {offset:.4f} " if offset > 0 else ""
    with tempfile.TemporaryDirectory() as tmp:
        mid = Path(tmp) / "shifted.wav"
        cmd = ["ffmpeg", "-v", "error", "-y"] + start.split() + ["-i", str(wav), "-af",
               f"{pre}apad", "-t", f"{seconds + TAIL:.4f}", str(mid)]
        subprocess.run(cmd, check=True)
        _, peak = probe(mid)
        gain = min(4., .85 / max(peak, 1e-6))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mid), "-af",
                        f"volume={gain:.6f},afade=t=out:st={seconds:.4f}:d={TAIL}",
                        "-c:a", "libmp3lame", "-b:a", "192k", str(mp3)], check=True)
    dur, peak = probe(mp3)
    if not seconds - .04 <= dur <= seconds + 2 or not .002 < peak < .95:
        raise ValueError(f"render check failed: {dur:.2f}s peak {peak:.3f}")
    return round(dur, 5), round(peak, 5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--title", required=True)
    ap.add_argument("--desc", default="AI作曲（ACE Music・試作）")
    ap.add_argument("--icon", default="🎧")
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--install", type=Path, metavar="DOCS")
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args()
    import librosa
    text = score_text(a.run)
    s = parse(text)
    bpm = tempo(text)
    mel = lead_voice(s)
    if s["length"] < a.bars * 32:
        raise SystemExit(f"score has {s['length'] / 32:.1f} bars, fewer than {a.bars}")
    y, sr = librosa.load(a.run / "music.wav", sr=22050, mono=True)
    offset, sal, base = find_offset(y, sr, mel, bpm)
    seconds = a.bars * 4 * 60 / bpm
    if offset + seconds > len(y) / sr + 0.05:
        raise SystemExit(f"audio ends at {len(y) / sr:.1f}s, before bar {a.bars} ({offset + seconds:.1f}s)")
    melody = bar_melody(mel, a.bars)
    stages = []
    for level in ("easy", "normal", "hard"):
        suffix, note, _ = LEVELS[level]
        part = level_melody(melody, level)
        stage = dict(title=f"{a.title} {suffix}".strip(), genre="pop", icon=a.icon, desc=f"{a.desc} · {note}",
                     bpm=bpm, source=SOURCE, bars=stage_bars(part))
        check(part, stage)
        stages.append(stage)
    a.out.mkdir(parents=True, exist_ok=True)
    name = slug(a.title).replace("ai-jpop-", "ai-ace-") + ".mp3"
    dur, peak = render(a.run / "music.wav", a.out / name, offset, seconds)
    tracks = [dict(title=st["title"], bpm=bpm, bars=a.bars, swing=.5, file=name, peak=peak, duration=dur)
              for st in stages]
    (a.out / "stages.json").write_text(json.dumps(stages, ensure_ascii=False), encoding="utf-8")
    (a.out / "tracks.json").write_text(json.dumps(tracks, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.install:
        install(a.install, stages, tracks, a.out / name, a.replace)
    print(json.dumps(dict(file=name, bpm=bpm, offset=round(float(offset), 3), salience=round(float(sal), 2),
                          salience_median=round(base, 2), duration=dur, peak=peak, installed=bool(a.install),
                          empty_bars=sum(not b for b in melody),
                          charts={st["title"]: len(onsets(st)) for st in stages}), ensure_ascii=False))


if __name__ == "__main__":
    main()
