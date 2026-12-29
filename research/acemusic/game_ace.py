"""Turn an ACE Music V1 Flash run (music.wav + the ABC score it wrote) into Beat-Paradise stages.

    python research/acemusic/game_ace.py RUN_DIR --title "Title" --out OUT [--bars 32] [--genre pop] [--install DOCS]

ACE writes the score first, then sings/plays it at the score's tempo. This script:
  1. takes the last ABC text from RUN_DIR/events.jsonl (or RUN_DIR/score.abc);
  2. finds where score bar 1 falls in the audio: on a strict grid at the score tempo,
     the offset where the lead's notes are most salient in a constant-Q spectrum
     (coarse sixteenth steps, then 5 ms steps);
  3. shifts the audio so bar 1's downbeat is at 0 s (silence is added when bar 1 starts
     before the recording), keeps up to --bars bars (fewer, down to --min-bars, when the
     score or the audio is shorter) plus a short fade, peak 0.85;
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
        raise ValueError("no score in this run (generate with --abc)")
    p.write_text(best, encoding="utf-8")
    return best


def lead_voice(s):
    for v in ("Ins", "Vocal"):
        if any(n[2] is not None for n in s["voices"].get(v, [])):
            return [n for n in s["voices"][v] if n[2] is not None]
    raise ValueError("score has no melody")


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


def _rests(start, end):
    """Rests from `start` to `end` (beats in a bar): an eighth up to the next beat,
    then half rests on beats 1 and 3, quarter rests otherwise."""
    out, t = [], start
    while t < end - 1e-9:
        v = .5 if t % 1 or end - t < 1 else 2 if t % 2 == 0 and end - t >= 2 else 1
        out.append([v, 0, 0, 0]); t += v
    return out


def tap_bars(taps, n):
    """Chart bars from tap times (beats from the start, on the eighth-note grid).
    Each tap is written as a quarter note when it is on a beat and the next tap is
    at least a beat away, otherwise as an eighth; the rest of the time is rests.
    Only quarters, eighths and plain rests, so the score reads at a glance."""
    by_bar = [[] for _ in range(n)]
    for t in sorted(set(taps)):
        if t % .5 or not 0 <= t < 4 * n:
            raise ValueError(f"tap {t} is off the eighth-note grid")
        by_bar[int(t // 4)].append(t % 4)
    bars = []
    for i, ts in enumerate(by_bar):
        row, cur = [], 0.
        for k, t in enumerate(ts):
            row += _rests(cur, t)
            nxt = ts[k + 1] if k + 1 < len(ts) else 4.
            v = 1 if t % 1 == 0 and nxt - t >= 1 else .5
            accent = int(k == 0 and t == 0 and i >= 16 and i % 4 == 0)  # chorus phrase starts
            row.append([v, 1, accent, 0]); cur = t + v
        row += _rests(cur, 4.)
        bars.append(row)
    return bars


def loudness(audio, rate=11025, hop=256):
    """Level of an audio file in dB below its loudest moment, one value per `hop` samples."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.int16).astype(np.float32)
    frames = y[:len(y) // hop * hop].reshape(-1, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-9)
    return 20 * np.log10(rms / rms.max()), hop / rate


def audible_beats(audio, bpm, floor=-30., window=.1, start=0.):
    """A test for chart times (in beats): is the music sounding there? True when the audio
    gets within `floor` dB of its loudest moment in the `window` seconds after the beat.
    Keeps taps out of the silence before the music starts and out of quiet breaks."""
    db, step = loudness(audio)
    def ok(beat):
        i = max(0, int((start + beat * 60 / bpm) / step))
        return i < len(db) and db[i:i + max(1, int(window / step))].max() >= floor
    return ok


def level_taps(melody_taps, bpm, audible=None):
    """Tap times for each level, all on melody notes the listener can hear (beats from
    the start). Bars without such notes are left as rests.
    easy: melody notes that start on a beat (the first note of a bar that has none);
    normal: easy plus the off-beat eighths that do not continue a run of eighths;
    hard: every melody note on the eighth-note grid (sixteenths are left out)."""
    hard = [t for t in melody_taps if t % .5 == 0 and (audible is None or audible(t))]
    on = set(hard)
    easy = [t for t in hard if t % 1 == 0]
    beats = {int(t // 4) for t in easy}
    easy = sorted(easy + [min(t for t in hard if t // 4 == b) for b in {int(t // 4) for t in hard} - beats])
    normal = sorted(set(easy) | {t for t in hard if t % 1 and not (t - .5 in on and t - 1 in on)})
    return dict(easy=easy, normal=normal, hard=hard)


def lead_rest_bars(charts):
    """Whole bars of rest before the first tap of any level (Hard has the earliest taps).
    Those bars are cut, with the audio under them, so taps start right after the count-in."""
    k = 0
    while k < len(charts["hard"]) and not any(hit for _, hit, *_ in charts["hard"][k]):
        k += 1
    return k


def trim_audio(src, dst, seconds):
    """Copy an mp3 without its first `seconds`, or with `-seconds` of silence added in front when
    negative (re-encoded at the game's bitrate). Decoding honours the encoder delay, so the cut is exact."""
    if seconds >= 0:
        cmd = ["-ss", f"{seconds:.6f}", "-i", str(src), "-af", "afade=t=in:d=0.005"]
    else:
        cmd = ["-i", str(src), "-af", f"adelay={-seconds * 1000:.3f}:all=1"]
    subprocess.run(["ffmpeg", "-v", "error", "-y"] + cmd + ["-c:a", "libmp3lame", "-b:a", "192k", str(dst)], check=True)
    dur, peak = probe(dst)
    return round(dur, 5), round(peak, 5)


def level_charts(melody_taps, n, bpm, audible=None):
    return {k: tap_bars(v, n) for k, v in level_taps(melody_taps, bpm, audible).items()}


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


def tempo_steadiness(audio, bpm, bars, hop=32, rate=44100):
    """How steadily the music keeps one tempo. Folds the onset strength (above 1.5 kHz) of every
    8 beats on the score's beat grid, finds where the beats really fall, and fits a line through
    those times (a constant offset and a constant tempo error are corrected per song later).
    Returns (residual in ms, pulse strength). ACE sometimes drifts: the residual then grows to tens
    of ms, which no single tempo can fix, so the game could not stay in time with it."""
    import librosa
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(rate), "-af",
                          "highpass=f=1500", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    env = librosa.onset.onset_strength(y=y, sr=rate, hop_length=hop, n_fft=512, center=True)
    n, ft = bars * 4, np.arange(len(env)) * hop / rate
    # ACE often plays a few tenths of a percent off the score's tempo: find that tempo first
    beats, lags, best = np.arange(1, n - 1), np.arange(-.1, .1001, .0015), (-1., 60 / bpm, 0.)
    for r in np.arange(.985, 1.0151, .0002):
        sc = np.interp(beats[None, :] * 60 / bpm * r + lags[:, None], ft, env, left=0, right=0).sum(1)
        if sc.max() > best[0]:
            best = (sc.max(), 60 / bpm * r, lags[int(sc.argmax())])
    _, p, t0 = best
    w = int(.12 * rate / hop)
    at, lag, peak = [], [], []
    for s in range(0, n, 8):
        acc = np.zeros(2 * w + 1)
        for b in range(max(s, 1), min(s + 8, n - 1)):
            c = int(round((t0 + b * p) * rate / hop))
            if c - w >= 0 and c + w + 1 <= len(env):
                acc += env[c - w:c + w + 1]
        if not acc.any():
            continue
        i = int(acc.argmax())
        at.append(s + 4); lag.append((i - w) * hop / rate * 1000); peak.append(acc[i] / (np.median(acc) + 1e-9))
    at, lag, peak = map(np.array, (at, lag, peak))
    keep = peak >= 1.6  # sections with a clear beat
    for _ in range(4):  # robust line: drop sections far from it (a syncopated intro, a break)
        if keep.sum() < 6:
            return 99., float(np.median(peak))
        k, c = np.polyfit(at[keep], lag[keep], 1)
        res = np.abs(lag - (c + k * at))
        keep &= res <= max(4., 3 * np.median(res[keep]))
    k, c = np.polyfit(at[keep], lag[keep], 1)
    if keep.sum() < .6 * len(at):  # most of the song must follow one tempo
        return 99., float(np.median(peak))
    return float(np.sqrt(np.mean((lag[keep] - (c + k * at[keep])) ** 2))), float(np.median(peak))


def convert(run, title, out, bars=32, min_bars=24, genre="pop", desc="AI作曲（ACE Music・試作）", icon="🎧",
            min_ratio=1.5):
    """Make the stages and the mp3 for one run. Returns (stages, tracks, mp3 path, report).

    Uses up to `bars` bars, fewer (down to `min_bars`) when the score or audio is shorter.
    Raises ValueError when the run is unusable."""
    import librosa
    text = score_text(run)
    s = parse(text)
    bpm = tempo(text)
    if not bpm:
        raise ValueError("score has no tempo")
    if s["bad_bars"]:
        raise ValueError(f"score has bars that do not add up: {s['bad_bars'][:4]}")
    mel = lead_voice(s)
    y, sr = librosa.load(run / "music.wav", sr=22050, mono=True)
    offset, sal, base = find_offset(y, sr, mel, bpm)
    bar_s = 4 * 60 / bpm
    fit = min(bars, int(s["length"] // 32), int((len(y) / sr + 0.05 - offset) // bar_s))
    if fit < min_bars:
        raise ValueError(f"only {fit} bars of score and audio, fewer than {min_bars}")
    if sal < min_ratio * base:
        raise ValueError(f"melody not found in the audio (salience {sal:.2f} vs {base:.2f})")
    melody = bar_melody(mel, fit)
    if sum(not b for b in melody) > fit // 4:
        raise ValueError("too many bars without melody")
    full = dict(bars=stage_bars(melody))
    check(melody, full)
    out.mkdir(parents=True, exist_ok=True)
    name = slug(title).replace("ai-jpop-", "ai-ace-") + ".mp3"
    dur, peak = render(run / "music.wav", out / name, offset, fit * bar_s)
    charts = level_charts(onsets(full), fit, bpm, audible_beats(out / name, bpm))
    lead = lead_rest_bars(charts)
    if lead:  # start the song at the first bar with a tap
        offset += lead * bar_s; fit -= lead
        charts = {k: v[lead:] for k, v in charts.items()}
        dur, peak = render(run / "music.wav", out / name, offset, fit * bar_s)
    notes = dict(easy="拍の頭のメロディ", normal="8分音符を少し", hard="8分音符までのメロディ")
    stages = []
    for level in ("easy", "normal", "hard"):
        suffix = LEVELS[level][0]
        stages.append(dict(title=f"{title} {suffix}".strip(), genre=genre, icon=icon, desc=f"{desc} · {notes[level]}",
                           bpm=bpm, source=SOURCE, bars=charts[level]))
    tracks = [dict(title=st["title"], bpm=bpm, bars=fit, swing=.5, file=name, peak=peak, duration=dur)
              for st in stages]
    report = dict(file=name, bpm=bpm, bars=fit, start_bar=lead, offset=round(float(offset), 3), salience=round(float(sal), 2),
                  salience_median=round(float(base), 2), duration=dur, peak=peak,
                  empty_bars=sum(not b for b in melody), charts={st["title"]: len(onsets(st)) for st in stages})
    return stages, tracks, out / name, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--title", required=True)
    ap.add_argument("--desc", default="AI作曲（ACE Music・試作）")
    ap.add_argument("--genre", default="pop")
    ap.add_argument("--icon", default="🎧")
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--min-bars", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--install", type=Path, metavar="DOCS")
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args()
    stages, tracks, mp3, report = convert(a.run, a.title, a.out, a.bars, a.min_bars, a.genre, a.desc, a.icon)
    (a.out / "stages.json").write_text(json.dumps(stages, ensure_ascii=False), encoding="utf-8")
    (a.out / "tracks.json").write_text(json.dumps(tracks, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.install:
        install(a.install, stages, tracks, mp3, a.replace)
    print(json.dumps(dict(report, installed=bool(a.install)), ensure_ascii=False))


if __name__ == "__main__":
    main()
