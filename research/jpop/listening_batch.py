"""Build a blind pairwise (A/B) listening batch from candidate melodies.

Every candidate is a 32-bar melody over the fixed `pop_seed.CHORDS` plan and is
rendered with the same arrangement, so a listener compares melodies only.
The page never shows which pipeline produced a candidate; labels stay in
batch.json for analysis after the listening session.

    python research/jpop/listening_batch.py --out listening \
        --candidate audition=result/audition/melody.json \
        --candidate connection=result/connection-audition/connection-melody.json \
        --include-seed --pairs 10 --soundfont /usr/share/sounds/sf2/TimGM6mb.sf2

The exported feedback JSON is self-contained (candidate features included);
fit a listener preference model from it with preference.py.
"""
import argparse, hashlib, itertools, json, random
from pathlib import Path
import numpy as np
import train
from pop_seed import CHORDS, MELODY

HERE = Path(__file__).resolve().parent
BARS = len(CHORDS)


def load_melody(path):
    mel = json.loads(Path(path).read_text(encoding="utf-8"))
    return check_melody(mel, str(path))


def check_melody(mel, name="melody"):
    if not isinstance(mel, list) or len(mel) != BARS:
        raise ValueError(f"{name}: expected {BARS} bars")
    out = []
    for i, bar in enumerate(mel):
        if not bar:
            raise ValueError(f"{name}: bar {i+1} is empty")
        notes = []
        for note in bar:
            p, t, d = note
            # Onsets stay inside their bar; a note may be tied over the barline
            # (connection_study does this) but must end before the song does.
            if not (0 <= p <= 127 and 0 <= t < 4 and d > 0 and i * 4 + t + d <= BARS * 4 + .01):
                raise ValueError(f"{name}: invalid note {note} in bar {i+1}")
            notes.append([int(p), float(t), float(d)])
        out.append(notes)
    return out


def window_arrays(bars, start):
    entries = [(p, i * 4 + t, d, set(v % 12 for v in CHORDS[start + i][2]) | {CHORDS[start + i][1] % 12})
               for i, bar in enumerate(bars) for p, t, d in bar]
    p, t, d, tones = zip(*entries)
    t = np.array(t, float)
    return dict(p=np.array(p), t=t, d=np.array(d, float), T=len(bars) * 4, tones=tones, strong=abs(t % 4) < .001)


def window_vector(bars, start):
    return train.vector(window_arrays(bars, start))


def song_vector(mel):
    """Mean of the 4-bar window features used by pop_generate's rankers.

    Because the preference model is linear, a change confined to one window
    moves the song score by exactly 1/8 of that window's score change, so
    pop_generate can apply the listener model window by window."""
    return np.mean([window_vector(mel[s:s + 4], s) for s in range(0, BARS, 4)], axis=0)


def melody_id(mel):
    return hashlib.sha256(json.dumps(mel, separators=(",", ":")).encode()).hexdigest()[:12]


def load_preference(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    m = data["model"]
    if tuple(m["feature_names"]) != tuple(train.FEATURES):
        raise ValueError("preference model uses different features")
    return np.array(m["weights"]) / np.array(m["scale"])


def choose_pairs(ids, vectors, count, rng, preference=None):
    pairs = list(itertools.combinations(ids, 2))
    rng.shuffle(pairs)
    if preference is not None:
        # Ask about the pairs the current listener model is least sure about.
        pairs.sort(key=lambda ab: abs(float((vectors[ab[0]] - vectors[ab[1]]) @ preference)))
    chosen = []
    used = {i: 0 for i in ids}
    # Make sure every candidate is heard at least once before repeating others.
    for a, b in pairs:
        if len(chosen) >= count:
            break
        if used[a] == 0 or used[b] == 0:
            chosen.append((a, b)); used[a] += 1; used[b] += 1
    for ab in pairs:
        if len(chosen) >= count:
            break
        if ab not in chosen:
            chosen.append(ab)
    rng.shuffle(chosen)
    # Randomize which side each candidate is presented on.
    return [(a, b) if rng.random() < .5 else (b, a) for a, b in chosen]


def build(candidates, out, pairs=10, seed=20261219, preference=None, soundfont=None, phrase_shape=True):
    """candidates: list of (label, melody). Identical melodies are merged."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("output directory must be new or empty")
    (out / "audio").mkdir(parents=True, exist_ok=True)
    merged = {}
    for label, mel in candidates:
        mel = check_melody(mel, label)
        ident = melody_id(mel)
        merged.setdefault(ident, dict(id=ident, labels=[], melody=mel))["labels"].append(label)
    if len(merged) < 2:
        raise ValueError("need at least two distinct candidate melodies")
    ids = sorted(merged)
    vectors = {i: song_vector(merged[i]["melody"]) for i in ids}
    rng = random.Random(seed)
    pref = load_preference(preference) if preference else None
    chosen = choose_pairs(ids, vectors, min(pairs, len(ids) * (len(ids) - 1) // 2), rng, pref)
    rendered = False
    if soundfont:
        from pop_render import render_song
        for i in ids:
            base = out / "audio" / i
            render_song(merged[i]["melody"], base, soundfont, phrase_shape=phrase_shape)
            Path(str(base) + ".wav").unlink(missing_ok=True)
        rendered = True
    batch = hashlib.sha256(json.dumps(chosen).encode()).hexdigest()[:12]
    page_candidates = [dict(id=i, audio=f"audio/{i}.mp3", features=[round(float(x), 6) for x in vectors[i]]) for i in ids]
    page = dict(version=1, batch=batch, feature_names=list(train.FEATURES), rendered=rendered,
                candidates=page_candidates, pairs=[dict(a=a, b=b) for a, b in chosen])
    meta = dict(page, seed=seed, phrase_shape=phrase_shape, preference_model=str(preference) if preference else None,
                candidates=[dict(c, labels=merged[c["id"]]["labels"], melody=merged[c["id"]]["melody"]) for c in page_candidates])
    (out / "batch.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    html = (HERE / "listening_review.html").read_text(encoding="utf-8")
    html = html.replace("__BATCH__", json.dumps(page, ensure_ascii=False).replace("<", "\\u003c"))
    (out / "index.html").write_text(html, encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--candidate", action="append", default=[], metavar="LABEL=PATH",
                    help="melody JSON (32 bars of [pitch, beat, duration]); repeatable")
    ap.add_argument("--include-seed", action="store_true", help="add the hand-written seed theme as a candidate")
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--preference", type=Path, help="existing preference.json: pick the most uncertain pairs first")
    ap.add_argument("--soundfont", type=Path)
    ap.add_argument("--no-phrase-shape", action="store_true", help="render without authored phrase dynamics")
    a = ap.parse_args()
    cands = []
    if a.include_seed:
        cands.append(("seed", MELODY))
    for spec in a.candidate:
        label, sep, path = spec.partition("=")
        if not sep:
            ap.error(f"--candidate needs LABEL=PATH: {spec}")
        if not Path(path).exists():
            print(f"skip {label}: {path} not found", flush=True)
            continue
        cands.append((label, load_melody(path)))
    meta = build(cands, a.out, a.pairs, a.seed, a.preference, a.soundfont, not a.no_phrase_shape)
    print(json.dumps(dict(batch=meta["batch"], candidates={c["id"]: c["labels"] for c in meta["candidates"]},
                          pairs=len(meta["pairs"]), rendered=meta["rendered"]), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
