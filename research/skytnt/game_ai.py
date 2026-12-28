"""Turn a SkyTNT planned song (MIDI, lead on channel 3) into a Beat-Paradise stage set.

    python research/skytnt/game_ai.py SONG.mid --title "Skyline Flute" --out OUT \
        --soundfont /usr/share/sounds/sf2/FluidR3_GM.sf2 [--install DOCS]

The chart taps the lead's note onsets, quantized to sixteenths, one tap per onset (the
highest note wins). Easy taps beats 1 and 3, Normal every beat; a bar where that leaves
nothing keeps its first note. The recording is the whole MIDI after mix.py's
rebalance (or polish.py's expressive pass with --plan), rendered with the given
SoundFont, trimmed to the chart plus a short fade.

Research only: SkyTNT code and weights are Apache-2.0, but the rights to its
training data (Los Angeles / Monster MIDI datasets) have not been reviewed.
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jpop"))
sys.path.insert(0, os.environ.get("SKYTNT_CODE", "skytnt-code"))
import MIDI  # noqa: E402  (SkyTNT's MIDI.py)
from game_song import stage_bars, check, install, probe, slug, onsets, LEVELS, TAIL  # noqa: E402

SOURCE = "ai-skytnt"


def lead_melody(score, bars, channel=3):
    """[[pitch, beat_in_bar, length_in_beats], ...] per bar from the lead channel."""
    tpq = score[0]
    notes = [e for tr in score[1:] for e in tr if e[0] == "note" and e[3] == channel]
    by_onset = {}
    for _, t, d, _, p, _ in notes:
        q = round(t * 4 / tpq)  # sixteenths
        if q < bars * 16 and (q not in by_onset or p > by_onset[q][0]):
            by_onset[q] = (p, max(1, round(d * 4 / tpq)))
    keys = sorted(by_onset)
    out = [[] for _ in range(bars)]
    for k, q in enumerate(keys):
        p, d = by_onset[q]
        bar_end = (q // 16 + 1) * 16
        nxt = keys[k + 1] if k + 1 < len(keys) else bar_end
        d = max(1, min(d, nxt - q, bar_end - q))
        out[q // 16].append([p, (q % 16) / 4, d / 4])
    return out


def level_melody(melody, level):
    keep = LEVELS[level][2]
    out = []
    for bar in melody:
        kept = [n for n in bar if keep(n[1])]
        out.append(kept or bar[:1])
    return out


def tempo_bpm(score):
    for tr in score[1:]:
        for e in tr:
            if e[0] == "set_tempo":
                return round(6e7 / e[2])
    return 120


def render(mid, mp3, soundfont, seconds, plan=None):
    with tempfile.TemporaryDirectory() as tmp:
        mixed, wav = Path(tmp) / "mix.mid", Path(tmp) / "song.wav"
        if plan:  # expressive pass (polish.py) driven by the song plan
            subprocess.run([sys.executable, str(HERE / "polish.py"), str(mid), str(mixed), str(plan)], check=True)
        else:
            subprocess.run([sys.executable, str(HERE / "mix.py"), str(mid), str(mixed)], check=True)
        subprocess.run(["fluidsynth", "-ni", "-g", "0.7", "-r", "44100", "-F", str(wav), str(soundfont), str(mixed)],
                       check=True, capture_output=True)
        _, peak = probe(wav)
        gain = min(1., .85 / max(peak, 1e-6))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-af",
                        f"volume={gain:.6f},afade=t=out:st={seconds:.4f}:d={TAIL}", "-t", f"{seconds + TAIL:.4f}",
                        "-c:a", "libmp3lame", "-b:a", "160k", str(mp3)], check=True)
    dur, peak = probe(mp3)
    if not seconds - .04 <= dur <= seconds + 2 or not .002 < peak < .95:
        raise ValueError(f"render check failed: {dur:.2f}s peak {peak:.3f}")
    return round(dur, 5), round(peak, 5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mid", type=Path)
    ap.add_argument("--title", required=True)
    ap.add_argument("--desc", default="AI作曲（作曲専用AI・試作）")
    ap.add_argument("--icon", default="🎶")
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--soundfont", type=Path, required=True)
    ap.add_argument("--install", type=Path, metavar="DOCS")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--plan", type=Path, help="song plan JSON: render through polish.py instead of mix.py")
    a = ap.parse_args()
    score = MIDI.midi2score(a.mid.read_bytes())
    bpm = tempo_bpm(score)
    melody = lead_melody(score, a.bars)
    stages = []
    for level in ("easy", "normal", "hard"):
        suffix, note, _ = LEVELS[level]
        part = level_melody(melody, level)
        stage = dict(title=f"{a.title} {suffix}".strip(), genre="pop", icon=a.icon, desc=f"{a.desc} · {note}",
                     bpm=bpm, source=SOURCE, bars=stage_bars(part))
        check(part, stage)
        stages.append(stage)
    a.out.mkdir(parents=True, exist_ok=True)
    name = slug(a.title).replace("ai-jpop-", "ai-skytnt-") + ".mp3"
    dur, peak = render(a.mid, a.out / name, a.soundfont, a.bars * 4 * 60 / bpm, a.plan)
    tracks = [dict(title=s["title"], bpm=bpm, bars=len(s["bars"]), swing=.5, file=name, peak=peak, duration=dur)
              for s in stages]
    (a.out / "stages.json").write_text(json.dumps(stages, ensure_ascii=False), encoding="utf-8")
    (a.out / "tracks.json").write_text(json.dumps(tracks, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.install:
        install(a.install, stages, tracks, a.out / name, a.replace)
    print(json.dumps(dict(file=name, bpm=bpm, duration=dur, peak=peak, installed=bool(a.install),
                          empty_bars=sum(not b for b in melody),
                          charts={s["title"]: len(onsets(s)) for s in stages}), ensure_ascii=False))


if __name__ == "__main__":
    main()
