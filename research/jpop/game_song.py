"""Turn a composed J-pop study melody into a playable Beat-Paradise stage.

    python research/jpop/game_song.py MELODY.json --title "Morning Platform" \
        --out game-song --soundfont /usr/share/sounds/sf2/TimGM6mb.sf2 [--install docs]

The chart taps exactly the melody's note onsets; the recorded audio is the same
fixed arrangement the listening study uses (pop_render, phrase shaping on),
trimmed so the game accepts it (downbeat at 0 s, at most 2 s longer than the
chart). --install appends the stage to DIR/index.html and the track to
DIR/audio/manifest.json, refusing duplicates.

The melody was selected with models fitted on RWC and JSMel, which are
CC BY-NC 4.0. Keep the result off public/commercial releases until those
terms and a listening review are settled.
"""
import argparse, json, re, shutil, subprocess, tempfile
from pathlib import Path
from pop_seed import CHORDS

NOTATION = (4, 2, 1, .75, .5, .25)
BPM = 112
TAIL = 1.2  # seconds kept after the last bar, faded out
SOURCE = "ai-jpop"


def pieces(d):
    """Split a length in beats into the game's notation values."""
    out = []
    while d > 1e-9:
        v = next(v for v in NOTATION if v <= d + 1e-9)
        out.append(v); d -= v
    if abs(d) > 1e-6:
        raise ValueError("length off the sixteenth grid")
    return out


def stage_bars(melody):
    """[[duration, hit, accent, tie], ...] per bar; a hit on every note onset."""
    bars = []
    for i, bar in enumerate(melody):
        notes = sorted((tuple(n) for n in bar), key=lambda n: n[1])
        row, cur = [], 0.
        for k, (p, t, d) in enumerate(notes):
            if t < cur - 1e-9 or (k + 1 < len(notes) and notes[k + 1][1] <= t):
                raise ValueError(f"two notes start together in bar {i + 1}")
            row += [[v, 0, 0, 0] for v in pieces(t - cur)]
            # Written length: rounded to a sixteenth (the seed shortens a few gates,
            # e.g. 0.43), never past the next onset or the barline.
            end = min(max(t + .25, round((t + d) * 4) / 4), notes[k + 1][1] if k + 1 < len(notes) else 4.)
            # Accent the first note of each chorus phrase (bars 17, 21, 25, 29).
            accent = int(k == 0 and i >= 16 and i % 4 == 0)
            for j, v in enumerate(pieces(end - t)):
                row.append([v, 1, accent if j == 0 else 0, int(j > 0)])
            cur = end
        row += [[v, 0, 0, 0] for v in pieces(4. - cur)]
        bars.append(row)
    return bars


def onsets(stage):
    out, t = [], 0.
    for bar in stage["bars"]:
        for d, hit, _, tie in bar:
            if hit and not tie:
                out.append(round(t, 6))
            t += d
    return out


def check(melody, stage):
    if len(melody) != len(stage["bars"]):
        raise ValueError("chart and melody differ in length")
    for i, bar in enumerate(stage["bars"]):
        if any(d not in NOTATION for d, *_ in bar) or abs(sum(d for d, *_ in bar) - 4) > 1e-9:
            raise ValueError(f"bad notation in bar {i + 1}")
    want = [round(i * 4 + t, 6) for i, bar in enumerate(melody) for _, t, _ in sorted(map(tuple, bar), key=lambda n: n[1])]
    if onsets(stage) != want:
        raise ValueError("chart does not tap the melody onsets")


def probe(path):
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                               capture_output=True, text=True, check=True).stdout)
    vol = subprocess.run(["ffmpeg", "-v", "info", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    peak_db = float(re.search(r"max_volume: (-?[\d.]+) dB", vol).group(1))
    return dur, 10 ** (peak_db / 20)


def render(melody, mp3, soundfont):
    from pop_render import render_song
    seconds = len(melody) * 4 * 60 / BPM
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "song"
        render_song(melody, base, soundfont, bpm=BPM, phrase_shape=True)
        _, peak = probe(base.with_suffix(".wav"))
        gain = min(1., .85 / max(peak, 1e-6))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(base.with_suffix(".wav")), "-af",
                        f"volume={gain:.6f},afade=t=out:st={seconds:.4f}:d={TAIL}", "-t", f"{seconds + TAIL:.4f}",
                        "-c:a", "libmp3lame", "-b:a", "160k", str(mp3)], check=True)
    dur, peak = probe(mp3)
    # Same limits the game applies when it loads a recording.
    if not seconds - .04 <= dur <= seconds + 2 or not .002 < peak < .95:
        raise ValueError(f"render check failed: {dur:.2f}s peak {peak:.3f}")
    return round(dur, 5), round(peak, 5)


def slug(title):
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if not s:
        raise ValueError("title needs letters or digits")
    return "ai-jpop-" + s


# Chart levels: which melody onsets are tapped. All levels share one recording.
LEVELS = {
    "easy": ("Easy", "1・3拍目だけ", lambda t: t % 2 == 0),
    "normal": ("Normal", "拍の頭の音", lambda t: t % 1 == 0),
    "hard": ("", "メロディの全音", lambda t: True),
}


def level_melody(melody, level):
    """Keep only the notes a level taps; untapped notes become rests in the chart."""
    keep = LEVELS[level][2]
    out = [[n for n in bar if keep(n[1])] for bar in melody]
    if not all(out):
        raise ValueError(f"{level}: a bar would have no taps")
    return out


def install(docs, stages_new, tracks_new, mp3, replace=False):
    """Append stages (and their tracks) to the game. With replace, earlier
    stages/tracks of the same file are removed first (re-composing a song)."""
    html_path, man_path = docs / "index.html", docs / "audio" / "manifest.json"
    html = html_path.read_text(encoding="utf-8")
    m = re.search(r"^const stages=(.*);$", html, re.M)
    stages = json.loads(m.group(1))
    man = json.loads(man_path.read_text(encoding="utf-8"))
    file = tracks_new[0]["file"]
    if replace:
        old = {t["title"] for t in man["tracks"] if t["file"] == file}
        stages = [s for s in stages if not (s.get("source") == SOURCE and s["title"] in old)]
        man["tracks"] = [t for t in man["tracks"] if t["file"] != file]
    titles = {s["title"] for s in stages}
    if any(s["title"] in titles for s in stages_new) or any(t["file"] == file for t in man["tracks"]):
        raise ValueError("a stage or track with this title already exists (use --replace)")
    stages += stages_new; man["tracks"] += tracks_new
    html = html[:m.start(1)] + json.dumps(stages, ensure_ascii=False, separators=(",", ":")) + html[m.end(1):]
    shutil.copyfile(mp3, docs / "audio" / file)
    html_path.write_text(html, encoding="utf-8")
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("melody", type=Path)
    ap.add_argument("--title", required=True)
    ap.add_argument("--desc", default="AI作曲 J-pop / 学習で選んだメロディ")
    ap.add_argument("--icon", default="🎤")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--soundfont", type=Path, required=True)
    ap.add_argument("--install", type=Path, metavar="DOCS", help="add to this game directory (index.html + audio/)")
    ap.add_argument("--levels", default="easy,normal,hard", help="comma-separated chart levels: " + ",".join(LEVELS))
    ap.add_argument("--replace", action="store_true", help="replace this song's earlier stages in the game")
    a = ap.parse_args()
    melody = json.loads(a.melody.read_text(encoding="utf-8"))
    if len(melody) != len(CHORDS):  # the study arrangement is 32 bars
        raise SystemExit(f"expected {len(CHORDS)} bars")
    stages = []
    for level in a.levels.split(","):
        suffix, note, _ = LEVELS[level]
        part = level_melody(melody, level)
        # source marks it as outside the hand-scored catalog (tools/audio-score.json).
        stage = dict(title=f"{a.title} {suffix}".strip(), genre="pop", icon=a.icon, desc=f"{a.desc} · {note}",
                     bpm=BPM, source=SOURCE, bars=stage_bars(part))
        check(part, stage)
        stages.append(stage)
    a.out.mkdir(parents=True, exist_ok=True)
    name = slug(a.title) + ".mp3"
    dur, peak = render(melody, a.out / name, a.soundfont)  # the full melody is always heard
    tracks = [dict(title=s["title"], bpm=BPM, bars=len(s["bars"]), swing=.5, file=name, peak=peak, duration=dur)
              for s in stages]
    (a.out / "stages.json").write_text(json.dumps(stages, ensure_ascii=False), encoding="utf-8")
    (a.out / "tracks.json").write_text(json.dumps(tracks, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.install:
        install(a.install, stages, tracks, a.out / name, a.replace)
    print(json.dumps(dict(file=name, duration=dur, peak=peak, installed=bool(a.install),
                          charts={s["title"]: len(onsets(s)) for s in stages}), ensure_ascii=False))


if __name__ == "__main__":
    main()
