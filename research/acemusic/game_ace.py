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
import argparse, hashlib, json, os, subprocess, sys, tempfile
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
    """Rests from `start` to `end` (beats in a bar): a sixteenth up to the next eighth, an eighth
    up to the next beat, then half rests on beats 1 and 3, quarter rests otherwise."""
    out, t = [], start
    while t < end - 1e-9:
        v = .25 if t % .5 or end - t < .5 else .5 if t % 1 or end - t < 1 else 2 if t % 2 == 0 and end - t >= 2 else 1
        out.append([v, 0, 0, 0]); t += v
    return out


def bar_starts(n):
    """Bar starts (beats) of `n` bars of 4/4, with the end: [0, 4, ..., 4n]. Charts accept any
    list of bar starts, so a song may have 3/4 bars or change meter."""
    return [4. * i for i in range(n + 1)] if isinstance(n, int) else [float(x) for x in n]


def bar_of(starts, t):
    """Index of the bar that holds beat t."""
    lo, hi = 0, len(starts) - 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= t + 1e-9:
            lo = mid
        else:
            hi = mid - 1
    return lo


def tap_bars(taps, n, grid=.5, hold=None):
    """Chart bars from tap times (beats from the start, on the eighth-note grid, or the sixteenth
    grid with grid=.25). `n` is a bar count (4/4) or a list of bar starts. Each tap is written as a
    quarter note when it is on a beat and the next tap is at least a beat away, as an eighth when it
    is on the eighth grid and the next tap is at least an eighth away, otherwise as a sixteenth; the
    rest of the time is rests. Only plain values, so the score reads at a glance.
    `hold(t, c, end)`: for an off-beat tap t with no tap on the next beat c, whether the music keeps
    sounding past c; then the note is tied over the beat up to `end` (タイ), otherwise a rest follows."""
    starts = bar_starts(n)
    by_bar = [[] for _ in range(len(starts) - 1)]
    for t in sorted(set(taps)):
        if (t % grid and not is_triplet(t)) or not 0 <= t < starts[-1]:
            raise ValueError(f"tap {t} is off the {'eighth' if grid == .5 else 'sixteenth'}-note grid")
        i = bar_of(starts, t)
        by_bar[i].append(t - starts[i])
    bars, carry = [], 0.
    for i, ts in enumerate(by_bar):
        size = starts[i + 1] - starts[i]
        row, cur = [], 0.
        if carry:  # a note tied over the bar line from the bar before
            row.append([carry, 1, 0, 1]); cur = carry
        carry = 0.
        nb = next((by_bar[j][0] + starts[j] - starts[i] for j in range(i + 1, len(by_bar)) if by_bar[j]), None)
        trip = {int(t // 1 + 1e-9) for t in ts if is_triplet(t)}
        for k, t in enumerate(ts):
            if t < cur - 1e-9:
                continue  # inside a triplet beat already written
            row += _rests(cur, t)
            if int(t // 1 + 1e-9) in trip and abs(t % 1) < 1e-6:  # a triplet beat
                hits = {round((u - t) * 3) for u in ts if t - 1e-9 <= u < t + 1 - 1e-9}
                if hits == {0, 2}:
                    row += [[2 * T3, 1, 0, 0], [T3, 1, 0, 0]]  # タータ
                elif hits == {0, 1}:
                    row += [[T3, 1, 0, 0], [2 * T3, 1, 0, 0]]
                else:
                    row += [[T3, int(h in hits), 0, 0] for h in range(3)]
                cur = t + 1
                continue
            nxt = ts[k + 1] if k + 1 < len(ts) else size
            if t % 1 == .5 and nxt - t >= 1.5 and not (t + 1.5 <= size and (t + 1.5 <= 2 or t >= 2)) \
                    and t + 1.5 <= size:  # off-beat eighth held over the middle of the bar: tie
                row += [[.5, 1, 0, 0], [1, 1, 0, 1]]; cur = t + 1.5
                continue
            if k + 1 == len(ts) and t == size - .5 and nb is not None and nb - size >= 1 and i + 1 < len(by_bar):
                row.append([.5, 1, 0, 0]); cur = size; carry = 1.  # held over the bar line
                continue
            gap, to_beat = nxt - t, 1 - t % 1
            c = t + to_beat
            if hold and grid == .25 and t % 1 in (.5, .75) and gap > to_beat + .2 and c < size - 1e-9 \
                    and int(c // 1 + 1e-9) not in trip:
                tail = .5 if nxt - c >= .5 and (c % 1 == 0) else .25
                if hold(starts[i] + t, starts[i] + c, starts[i] + c + tail):
                    row += [[to_beat, 1, 0, 0], [tail, 1, 0, 1]]; cur = c + tail  # held over the beat: tie
                    continue
            if t % 1 == 0 and gap >= 3 and t + 3 <= size and t <= 1:
                v = 3                            # dotted half
            elif t % 2 == 0 and gap >= 2 and t + 2 <= size:
                v = 2                            # half, on beats 1 and 3
            elif t % .5 == 0 and gap >= 1.5 and t + 1.5 <= size and (t % 1 == 0 or t + 1.5 <= 2 or t >= 2) \
                    and (t % 1 or gap < 2):
                v = 1.5                          # dotted quarter (an off-beat one stays inside its half bar;
                                                 # on a beat only when the next tap comes on its "and")
            elif t % 1 == 0 and gap >= 1:
                v = 1
            elif t % 1 == 0 and gap >= .75:
                v = .75                          # dotted eighth before a sixteenth
            elif t % .5 == 0 and gap >= .5:
                v = .5
            elif t % .5 and gap >= to_beat:  # a sixteenth after the eighth: hold it to the beat
                v = to_beat                      # (a dotted eighth or eighth, not a flag and a rest)
            elif t % 1 == 0 and gap >= .75:
                v = .75
            else:
                v = .25
            accent = int(k == 0 and t == 0 and i >= 16 and i % 4 == 0)  # chorus phrase starts
            row.append([v, 1, accent, 0]); cur = t + v
        row += _rests(cur, size)
        bars.append(row)
    return bars


def onset_curve(audio, bpm, start=0., rate=22050, n_fft=1024, hop=128):
    """Attack strength of the music at a time given in beats (spectral flux of the log spectrum,
    the strongest within 25 ms, scaled so 1 is a loud attack for this song). Shows where the
    drums and the band hit, for bars whose melody alone would be a flat run of eighths."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    k = (len(y) - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    mag = np.empty((k, n_fft // 2 + 1), np.float32)
    for a in range(0, k, 2048):  # in blocks, to keep memory small
        idx = np.arange(a, min(k, a + 2048))[:, None] * hop + np.arange(n_fft)[None, :]
        mag[a:a + len(idx)] = np.log1p(100 * np.abs(np.fft.rfft(y[idx] * win, axis=1)))
    flux = np.r_[0, np.maximum(np.diff(mag, axis=0), 0).sum(1)]
    times = (np.arange(k) * hop + n_fft / 2) / rate
    scale = np.percentile(flux, 98) + 1e-9
    p = 60 / bpm

    def strength(beat):
        t = start + beat * p
        sel = flux[(times >= t - .025) & (times <= t + .025)]
        return float(sel.max() / scale) if len(sel) else 0.
    return strength


def sustain_test(audio, bpm, strength, start=0., rate=22050, hop=256):
    """hold(t, c, end) for tap_bars: does the music keep sounding from an off-beat attack at t over
    the next beat c (the mid band 200 Hz-4 kHz at the middle of c..end still has 70 % of its level
    just after the attack) with no harder attack on c? Then the score ties the note over the beat
    (ベース・マガジン 石村順 第65回: the same hits, short with 16th rests or held with ties)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(rate), "-af",
                          "highpass=f=200,lowpass=f=4000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    k = len(y) // hop
    rms = np.sqrt((y[:k * hop].reshape(k, hop) ** 2).mean(1) + 1e-12)
    p = 60 / bpm

    def at(beat, lo, hi):
        a, b = int((start + (beat + lo) * p) * rate / hop), int((start + (beat + hi) * p) * rate / hop) + 1
        seg = rms[max(0, a):max(0, min(k, b))]
        return seg
    def hold(t, c, end):
        att = at(t, 0., .2)
        mid = at((c + end) / 2, -.04, .04)
        if not len(att) or not len(mid):
            return False
        return float(mid.mean()) >= .7 * float(att.max()) and strength(c) < strength(t)
    return hold


def drum_bands(audio, bpm, start=0., rate=22050, n_fft=1024, hop=128):
    """Attack strength in three bands, like onset_curve: kick (40-130 Hz), snare (150-350 Hz and
    1.5-4 kHz) and hi-hat (6-10 kHz). Each returns the strongest value within 25 ms of a time in beats."""
    st_ = Path(audio).stat()
    key = hashlib.sha1(f"bands1 {Path(audio).resolve()} {st_.st_size} {st_.st_mtime} {rate} {n_fft} {hop}".encode()).hexdigest()
    cache = Path(os.environ.get("ACE_AUDIO_CACHE", Path.home() / ".cache/beat-paradise-audio")) / f"{key}.npz"
    if cache.exists():
        z = np.load(cache)
        flux, times = {b: z[b] for b in ("kick", "snare", "hat")}, z["times"]
    else:
        flux, times = _band_flux(audio, rate, n_fft, hop)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, times=times, **flux)
    return _band_strengths(flux, times, bpm, start)


def _band_flux(audio, rate, n_fft, hop):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    k = (len(y) - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    hz = np.fft.rfftfreq(n_fft, 1 / rate)
    sel = {"kick": (hz >= 40) & (hz <= 130), "snare": ((hz >= 150) & (hz <= 350)) | ((hz >= 1500) & (hz <= 4000)),
           "hat": (hz >= 6000) & (hz <= 10000)}
    flux = {b: np.zeros(k, np.float32) for b in sel}
    prev = None
    for a in range(0, k, 2048):
        idx = np.arange(a, min(k, a + 2048))[:, None] * hop + np.arange(n_fft)[None, :]
        mag = np.log1p(100 * np.abs(np.fft.rfft(y[idx] * win, axis=1)))
        d = np.diff(np.vstack([mag[:1] if prev is None else prev, mag]), axis=0)
        prev = mag[-1:]
        for b, m in sel.items():
            flux[b][a:a + len(idx)] = np.maximum(d[:, m], 0).sum(1)
    times = (np.arange(k) * hop + n_fft / 2) / rate
    return flux, times


def _band_strengths(flux, times, bpm, start):
    p = 60 / bpm
    out = {}
    for b, f in flux.items():
        scale = np.percentile(f, 98) + 1e-9

        def strength(beat, f=f, scale=scale):
            t = start + beat * p
            i0, i1 = np.searchsorted(times, [t - .025, t + .025])
            return float(f[i0:i1 + 1].max() / scale) if i1 >= i0 and i0 < len(f) else 0.
        out[b] = strength
    return out


def curve_strength(env, bpm, start=0., rate=22050, hop=128):
    """Like onset_curve's strength, from a saved curve (harmonic_onsets.py): the strongest value
    within 25 ms of a time given in beats."""
    env = np.asarray(env, np.float32)
    p, w = 60 / bpm, max(1, int(round(.025 * rate / hop)))

    def strength(beat):
        i = int(round((start + beat * p) * rate / hop))
        if i + w < 0 or i - w >= len(env):
            return 0.
        return float(env[max(0, i - w):i + w + 1].max())
    return strength


def audio_taps(harm, starts, floor=.3, share=.45):
    """Tap times (beats, on the sixteenth grid) from the recording itself: where the pitched
    instruments (melody and chords, `harm` from curve_strength) start notes. A sixteenth is a tap
    when it is a peak (at least as strong as the sixteenths on either side) and hits at least
    `share` of the bar's strongest attack and `floor` overall. A bar with music but no such peak
    gets its strongest sixteenth. ACE's own score is not used: it can sit half a beat or a few
    beats off the recording, while the beat grid (sync_fit) is measured on the recording."""
    taps = []
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        grid = [a + k * .25 for k in range(int(round((b - a) * 4)))]
        v = {t: harm(t) for t in grid}
        top = max(v.values(), default=0.)
        if top < floor:
            continue
        cut = max(floor, share * top)
        bar = [t for t in grid if v[t] >= cut and v[t] >= harm(t - .25) and v[t] >= harm(t + .25)]
        taps += bar or [max(grid, key=v.get)]
    return taps


def swing_ratio(strength, beats):
    """Where the off-beat eighth falls in the beat (0.5 straight, about 0.6-0.67 swung), from the
    music's attacks folded over `beats` beats. Returns 0.5 unless a swung place (up to 0.70) hits
    clearly harder than both the straight eighth (0.5) and the straight sixteenth (0.75): music
    with straight sixteenths (samba, latin) is not swung."""
    xs = np.round(np.arange(.45, .7801, .01), 2)
    fold = {x: sum(strength(b + x) for b in range(1, int(beats) - 1)) for x in xs}
    r = max((x for x in xs if .56 <= x <= .70), key=lambda x: fold[x])
    near = lambda c: max(fold[x] for x in xs if abs(x - c) <= .02)  # noqa: E731
    return float(r) if fold[r] >= 1.15 * near(.5) and fold[r] >= 1.1 * near(.75) else .5


def _gallop(taps, bpm):
    """Sixteenths that stay playable: none when a sixteenth is shorter than 0.1 s, and never two
    off-eighth sixteenths in a row (a run of sixteenths becomes sixteenth-sixteenth-eighth)."""
    out, last = [], None
    for t in sorted(taps):
        if t % .5:
            if 15 / bpm < .1 or (last is not None and abs(t - .5 - last) < 1e-9):
                continue
            last = t
        out.append(t)
    return out


def _accent_bar(start, size, strength, audible, bpm):
    """Taps for one bar from where the music hits hardest: beat 1 and the strongest eighths (four,
    up to six when they hit at least 45 % as hard as the strongest), so the bar keeps rests, plus
    a sixteenth after a tapped eighth when it hits as hard as the strongest eighth."""
    eighths = [start + k * .5 for k in range(int(round(size * 2)))]
    st = {t: strength(t) for t in eighths}
    top = max(st.values()) or 1.
    order = [start] + sorted((t for t in eighths if t != start), key=lambda t: -st[t])
    # the strongest eighths: four at least, six at most, so every bar keeps some rests
    taps = set(order[:4]) | {t for t in order[4:6] if st[t] >= .45 * top}
    if all(t % 1 == 0 for t in taps):  # not just the four beats: add the strongest off-beat
        taps.add(max((t for t in eighths if t % 1), key=lambda t: st[t]))
    for t in eighths:
        if t in taps and strength(t + .25) >= .95 * top:
            taps.add(t + .25)
    return [t for t in _gallop(taps, bpm) if audible is None or audible(t)]


def _unflatten(taps, starts, strength, ok, offbeats):
    """Easy and Normal without bars on end of four straight quarter notes (an ostinato melody makes
    every beat a tap). Where two or more such bars follow each other, each is rebuilt from where
    the music hits hardest: beat 1 and the strongest other beats, keeping a rest; Normal also takes
    the strongest off-beat eighth. A bar where every beat is equally strong follows a phrase shape
    (1-2-3, 1-3, 1-2-3, 1-2-3-4) so the run still breathes."""
    bar = lambda t: bar_of(starts, t)  # noqa: E731
    by = {}
    for t in taps:
        by.setdefault(bar(t), []).append(t)
    def flat(b):
        size = starts[b + 1] - starts[b]
        return size >= 3 and sorted(by.get(b, [])) == [starts[b] + k for k in range(int(size))]
    fl = [flat(b) for b in range(len(starts) - 1)]
    out = []
    for b in range(len(starts) - 1):
        ts = by.get(b, [])
        if not fl[b] or not ((b and fl[b - 1]) or (b + 1 < len(fl) and fl[b + 1])):
            out += ts
            continue
        s0, size = starts[b], int(starts[b + 1] - starts[b])
        beats = [s0 + k for k in range(size)]
        st = {t: strength(t) for t in beats}
        top = max(st.values()) or 1.
        strong = [t for t in beats[1:] if st[t] >= .75 * top]
        if len(strong) >= size - 1:  # four on the floor: shape the phrase instead
            shape = [(0, 1, 2), (0, 2), (0, 1, 2), tuple(range(size))][b % 4]
            pick = [beats[k] for k in shape if k < size]
        else:
            pick = [s0] + sorted(sorted(beats[1:], key=lambda t: -st[t])[:2])
        if offbeats:
            off = max((t + .5 for t in beats if t + .5 < s0 + size and ok(t + .5)), key=strength, default=None)
            if off is not None:
                pick = sorted(set(pick) | {off})
        out += [t for t in pick if ok(t)]
    return sorted(out)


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


def level_taps(melody_taps, bpm, audible=None, strength=None, starts=None):
    """Tap times for each level, on notes the listener can hear (beats from the start).
    Bars without such notes are left as rests.
    easy: melody notes that start on a beat (the first note of a bar that has none);
    normal: easy plus the off-beat eighths that do not continue a run of eighths;
    hard: every melody note on the sixteenth grid, thinned by _gallop. Where the melody is a flat
    run of eighths or sixteenths for a whole bar (an ostinato), Hard follows the band's accents
    instead (with `strength` from onset_curve), so it never drums one note value for bars on end.
    At most two off-eighth sixteenths a bar."""
    ok = (lambda t: True) if audible is None else audible
    starts = starts or bar_starts(int(max(melody_taps, default=0) // 4) + 1)
    bar = lambda t: bar_of(starts, t)  # noqa: E731
    eighth = [t for t in melody_taps if t % .5 == 0 and ok(t)]
    on = set(eighth)
    easy = [t for t in eighth if t % 1 == 0]
    beats = {bar(t) for t in easy}
    easy = sorted(easy + [min(t for t in eighth if bar(t) == b) for b in {bar(t) for t in eighth} - beats])
    normal = sorted(set(easy) | {t for t in eighth if t % 1 and not (t - .5 in on and t - 1 in on)})
    if strength is not None:  # no bars on end of nothing but quarter notes
        easy, normal = _unflatten(easy, starts, strength, ok, False), _unflatten(normal, starts, strength, ok, True)
    hard = _gallop([t for t in melody_taps if t % .25 == 0 and ok(t)], bpm)
    if strength is not None:
        out = []
        quarters = lambda b: sorted(t for t in hard if bar(t) == b) == [starts[b] + k for k in range(int(starts[b + 1] - starts[b]))]  # noqa: E731
        for b in sorted({bar(t) for t in hard}):
            ts, size = [t for t in hard if bar(t) == b], starts[b + 1] - starts[b]
            flat = len(ts) >= 2 * size - 1 and all(t % .5 == 0 for t in ts) or len(ts) >= 3 * size or \
                quarters(b) and ((b > 0 and quarters(b - 1)) or (b + 2 < len(starts) and quarters(b + 1)))
            out += _accent_bar(starts[b], size, strength, audible, bpm) if flat else ts
        hard = sorted(set(out))
    rank = (lambda t: -strength(t)) if strength is not None else (lambda t: t)
    keep = set()
    for b in {bar(t) for t in hard}:  # at most two off-eighth sixteenths a bar
        keep |= set(sorted([t for t in hard if bar(t) == b and t % .5], key=rank)[:2])
    hard = [t for t in hard if t % .5 == 0 or t in keep]
    return dict(easy=easy, normal=normal, hard=hard)


def lead_rest_bars(charts):
    """Whole bars of rest before the first tap of any level (Hard has the earliest taps).
    Those bars are cut, with the audio under them, so taps start right after the count-in."""
    k = 0
    while k < len(charts["hard"]) and not any(any(hit for _, hit, *_ in c[k]) for c in charts.values()):
        k += 1
    return k


def trim_audio(src, dst, seconds, fade_at=None, fade=0., min_len=0.):
    """Copy an mp3 without its first `seconds`, or with `-seconds` of silence added in front when
    negative (re-encoded at the game's bitrate). Decoding honours the encoder delay, so the cut is
    exact. With `fade_at`, the copy fades out over `fade` seconds from there and ends with the fade.
    `min_len` pads the end with silence, so the copy never ends before the chart does.
    Results are kept in ACE_AUDIO_CACHE (default ~/.cache/beat-paradise-audio), keyed on the source
    and every cut setting, so a rebuild only re-encodes the songs whose cut changed."""
    import hashlib, os, shutil
    st = os.stat(src)
    key = hashlib.sha1(repr((str(src), st.st_size, st.st_mtime_ns, round(seconds, 6), fade_at and round(fade_at, 4),
                             round(fade, 4), round(min_len, 4))).encode()).hexdigest()
    cache = Path(os.environ.get("ACE_AUDIO_CACHE", Path.home() / ".cache" / "beat-paradise-audio"))
    hit = cache / (key + ".mp3")
    if hit.exists() and hit.with_suffix(".json").exists():
        shutil.copyfile(hit, dst)
        return tuple(json.loads(hit.with_suffix(".json").read_text()))
    out = _trim_audio(src, dst, seconds, fade_at, fade, min_len)
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dst, hit)
    hit.with_suffix(".json").write_text(json.dumps(out))
    return out


def _trim_audio(src, dst, seconds, fade_at, fade, min_len):
    if seconds >= 0:
        cmd, af = ["-ss", f"{seconds:.6f}", "-i", str(src)], ["afade=t=in:d=0.005"]
    else:
        cmd, af = ["-i", str(src)], [f"adelay={-seconds * 1000:.3f}:all=1"]
    if fade_at is not None:
        af.append(f"afade=t=out:st={fade_at:.4f}:d={fade:.4f}:curve=qsin")
    if min_len:
        af.append(f"apad=whole_dur={min_len:.4f}")
        cmd += ["-t", f"{max(fade_at + fade, min_len):.4f}"]
    subprocess.run(["ffmpeg", "-v", "error", "-y"] + cmd + ["-af", ",".join(af), "-c:a", "libmp3lame", "-b:a", "192k",
                    str(dst)], check=True)
    dur, peak = probe(dst)
    return round(dur, 5), round(peak, 5)


def vary_runs(taps, starts, strength, step, ok=None):
    """No bar repeats the bar before it more than once: in a run of identical bars every second
    one changes where the music allows. A busy bar (three taps or more) drops its weakest tap
    after the first; a light one gains the strongest free time on the `step` grid (1 = beats,
    .5 = eighths). The music decides, so the change answers what the song does there."""
    ok = ok or (lambda t: True)
    by = {}
    for t in taps:
        by.setdefault(bar_of(starts, t), []).append(t)
    rel = lambda b: tuple(round(t - starts[b], 3) for t in sorted(by.get(b, [])))  # noqa: E731
    out, prev, run, out_bar = [], None, 0, []
    for b in range(len(starts) - 1):
        ts = sorted(by.get(b, []))
        pat = rel(b)
        run = run + 1 if pat == prev and pat else 0
        prev = pat
        if run % 2 == 1:  # the second, fourth... identical bar in a row
            s0, size = starts[b], starts[b + 1] - starts[b]
            if len(ts) >= 3:
                ts.remove(min(ts[1:], key=strength))
            else:
                free = [s0 + k * step for k in range(int(round(size / step)))
                        if s0 + k * step not in ts and ok(s0 + k * step)]
                if free:
                    ts = sorted(ts + [max(free, key=strength)])
            prev = None  # the varied bar starts a new run
        size = starts[b + 1] - starts[b]
        quarters = lambda x, s0: len(x) >= 3 and sorted(x) == [s0 + k for k in range(int(size))]  # noqa: E731
        if b and quarters(ts, starts[b]) and quarters(out_bar, starts[b - 1]):
            ts.remove(min(ts[1:], key=strength))  # never two bars of plain quarter notes in a row
            prev = None
        out_bar = ts
        out += ts
    return out


def _densify_hard(taps, starts, drums, ok, bpm):
    """Hard with fewer plain quarter notes: every bar with music gets at least six taps (in 4/4,
    1.5 a beat) and two off-beats, taken from where the band hits hardest (`drums`, the full-mix
    attacks), plus up to two sixteenths where the drums hit hard. The melody taps stay."""
    by = {}
    for t in taps:
        by.setdefault(bar_of(starts, t), []).append(t)
    sixteenths = 15 / bpm >= .1
    out = []
    for b in range(len(starts) - 1):
        ts = set(by.get(b, []))
        if not ts:
            continue
        s0, size = starts[b], starts[b + 1] - starts[b]
        eighths = [s0 + k * .5 for k in range(int(round(size * 2))) if ok(s0 + k * .5)]
        top = max((drums(t) for t in eighths), default=0.) or 1.
        rank = sorted((t for t in eighths if t not in ts and drums(t) >= .3 * top), key=lambda t: -drums(t))
        offs = [t for t in rank if t % 1]
        while sum(1 for t in ts if t % 1) < 2 and offs:
            t = offs.pop(0); ts.add(t); rank.remove(t)
        while len(ts) < int(1.5 * size) and rank:
            ts.add(rank.pop(0))
        if sixteenths:
            extra = sorted((t + .25 for t in eighths if t in ts and t + .25 < s0 + size and t + .25 not in ts
                            and ok(t + .25) and drums(t + .25) >= .8 * top), key=lambda t: -drums(t))
            have = sum(1 for t in ts if t % .5)
            ts |= set(extra[:max(0, 2 - have)])
        out += sorted(ts)
    return out


# Rhythm cells for パーカス, from the straight 4/4 patterns of the rhythm dictionary at
# marimba.tokyo (rhythm-dictionary.html, Lv.1-Lv.2: 8ths, 16ths, dotted 8th + 16th, off-beats,
# syncopations, ties over the beat). Hits in beats from the start of the cell.
PERC_BEAT_CELLS = [(), (0,), (0.5,), (0, 0.5), (0, 0.75), (0.25, 0.75), (0.5, 0.75), (0, 0.25, 0.5), (0, 0.25, 0.75), (0, 0.5, 0.75), (0, 0.25, 0.5, 0.75),
                   # 16分休符で始まる形: 16分休符＋16分×3、16分休符＋16分＋8分、8分休符＋16分休符＋16分
                   (0.25, 0.5, 0.75), (0.25, 0.5), (0.75,),
                   # 16分2つ＋休み（1拍に2音の6形のうち、ここまでになかった形。ベース・マガジン 石村順 第65回）
                   (0, 0.25)]
PERC_TWO_BEAT_CELLS = [(0.0,), (0.0, 0.5), (0, 1), (0, 1.5), (0.5, 1.0), (0.5, 1.5), (1, 1.5), (1.5, 1.75), (0, 0.5, 1.0), (0, 0.5, 1.5), (0, 1, 1.5), (0, 1.5, 1.75), (0, 0.25, 0.5, 1.5), (0, 0.5, 1.0, 1.5), (0, 0.5, 1.5, 1.75), (0, 0.75, 1.0, 1.75), (0.25, 0.75, 1.25, 1.75), (0, 0.25, 0.5, 0.75, 1.0), (0, 0.25, 0.5, 1.0, 1.25, 1.5), (0, 0.25, 0.75, 1.0, 1.25, 1.75), (0, 0.5, 0.75, 1.0, 1.5, 1.75)]


T3 = 1 / 3
# 1拍3連符 (dictionary 12) and its long-short タータ (49), one beat each
TRIPLET_BEAT_CELLS = [(0, T3, 2 * T3), (0, 2 * T3)]


def is_triplet(t):
    f = t % 1
    return abs(f - T3) < 1e-6 or abs(f - 2 * T3) < 1e-6


def _perc_cells(sixteenths, triplets=(), straight_beats=None):
    """Two-beat cells: the dictionary's two-beat cells plus every pair of its one-beat cells;
    with `triplets` (one-beat triplet cells) also a triplet beat next to a straight beat."""
    cells = set(PERC_TWO_BEAT_CELLS)
    beats = [c for c in PERC_BEAT_CELLS if c] if straight_beats is None else straight_beats
    for tr in triplets:
        for c in beats + [()]:
            cells.add(tuple(tr) + tuple(round(t + 1, 2) for t in c))
            cells.add(tuple(c) + tuple(t + 1 for t in tr))
    for a in PERC_BEAT_CELLS:
        for b in PERC_BEAT_CELLS:
            c = tuple(a) + tuple(round(t + 1, 2) for t in b)
            if c:
                cells.add(c)
    if not sixteenths:
        cells = {c for c in cells if all(t % .5 == 0 or is_triplet(t) for t in c)}
    return sorted(cells)


def keep_triplets(taps):
    """A beat holding a triplet tap is a triplet beat: it keeps only its triplet taps and its
    downbeat (put back if a later step moved it), so the score can write it as a triplet."""
    taps = sorted(set(round(t, 9) for t in taps))
    trip = {int(t // 1 + 1e-9) for t in taps if is_triplet(t)}
    out = [t for t in taps if int(t // 1 + 1e-9) not in trip or is_triplet(t) or abs(t % 1) < 1e-6]
    out += [float(b) for b in trip if not any(abs(t - b) < 1e-6 for t in out)]
    return sorted(out)


def _sixteenth_rests(c):
    """Hits of a cell that the score writes after a sixteenth rest: on the e or a of a beat with
    no hit just before (an a after the beat's own hit is a dotted eighth, no rest)."""
    hs = set(c)
    return [t for t in c if not is_triplet(t) and abs(t % .5 - .25) < 1e-9 and t - .25 not in hs
               and not (abs(t % 1 - .75) < 1e-9 and t - .75 in hs and t - .5 not in hs)]


def cell_taps(starts, st, ok, cells, thr, melody=(), offbeat=0., breath=False, fill=False, max_hits=99, dotted=0., target=None,
              groove=(), echo=0., rest16=0.):
    """Taps chosen two beats at a time from rhythm cells: each half-bar takes the cell whose hits
    best match the band's attacks `st` (a hit under `thr` of the bar's strongest attack costs),
    with a bonus for hits on the melody's taps and for off-beat hits (`offbeat`, for a bouncing
    chart). Beat 1 of a bar is always hit. A cell used in the last two half-bars, or too often in
    the song, loses out. `breath`: the second bar of every four-bar phrase keeps one quiet
    half-bar (at most two hits); `fill`: the last half-bar of a phrase prefers a busy cell."""
    mel = set(melody)
    grv = {round(t, 4) for t in groove}  # the song's drum groove (groove_taps): hits there gain
    out, recent, used, chosen = [], [], {}, {}
    nb = len(starts) - 1
    limit = max(3, int(.12 * nb * 2))
    cells = [c for c in cells if len(c) <= max_hits]
    for b in range(nb):
        s0, size = starts[b], starts[b + 1] - starts[b]
        grid = [s0 + k * .25 for k in range(int(round(size * 4)))]
        if not any(ok(t) for t in grid):
            continue
        top = max((st(t) for t in grid if ok(t)), default=0.) or 1.
        halves = [s0 + h for h in range(0, int(round(size)), 2)]
        quiet = None
        if breath and b % 4 == 1 and len(halves) > 1:
            quiet = min(range(1, len(halves)), key=lambda h: sum(st(t) for t in grid if halves[h] <= t < halves[h] + 2))
        for hi, h0 in enumerate(halves):
            room = min(2., s0 + size - h0)
            best, score = None, -1e9
            for c in cells:
                if c[-1] >= room or (hi == 0 and c[0] != 0) or not all(ok(h0 + t) for t in c):
                    continue
                sc = sum(st(h0 + t) / top - thr + (.25 if h0 + t in mel else 0.) + (offbeat if t % 1 and not is_triplet(t) else 0.)
                         + (dotted if t % 1 == .75 and t - .75 in c else 0.)  # dotted 8th + 16th: a bounce
                         + (.22 if round(h0 + t, 4) in grv else 0.)
                         for t in c) - (.6 if len(c) >= 7 else 0.)
                if rest16:  # 16分休符 inside phrases too, but only where the music plays it: the band
                    # hits hard on that sixteenth and the one before is quieter
                    k = sum(1 for t in _sixteenth_rests(c) if st(h0 + t) >= .6 * top and st(h0 + t) > st(h0 + t - .25))
                    sc += rest16 * min(2, k)
                if echo and chosen.get((b - 4, hi)) == c:
                    sc += echo  # the phrase before played this: grooves repeat
                if any(is_triplet(t) for t in c):
                    sc -= .12  # triplets are the spice, only where the band clearly plays them
                if target is not None:
                    sc -= .45 * max(0., len(c) - target)  # the level's density
                if quiet == hi:
                    sc -= 9 * max(0, len(c) - 2)
                if fill and b % 4 == 3 and hi == len(halves) - 1:
                    sc += .2 * sum(1 for t in c if t >= 1)
                if c in recent[-2:]:
                    sc -= .7
                sc -= .25 * max(0, used.get(c, 0) - limit)
                if sc > score:
                    best, score = c, sc
            if best:
                out += [h0 + t for t in best]
                recent.append(best)
                used[best] = used.get(best, 0) + 1
                chosen[(b, hi)] = best
    return out


def percussion_taps(starts, drums, ok, bpm, straight=True, triplets=True, groove=(), echo=0.):
    """パーカス: a drummer's chart for sticks on a pad: busy, but it breathes like music. Every two
    beats take one rhythm cell from the rhythm dictionary (8ths, 16th runs, dotted 8th + 16th,
    off-beats, syncopations) that best matches where the band hits (see cell_taps)."""
    sixteenths = straight and 15 / bpm >= .075
    trip = TRIPLET_BEAT_CELLS if triplets and straight and 20 / bpm >= .1 else ()
    return cell_taps(starts, drums, ok, _perc_cells(sixteenths, trip), .35, breath=True, fill=True, groove=groove, echo=echo,
                     rest16=.3 if sixteenths else 0.)


def sixteenth_drive(starts, st):
    """How much this song itself plays 16ths: the mean attack on the e and a of the beats over the
    mean attack on the eighths (about .3 for a song in eighths, higher for funk-like 16th grooves)."""
    e8 = [st(starts[0] + k * .5) for k in range(int((starts[-1] - starts[0]) * 2))]
    e16 = [st(starts[0] + k * .5 + .25) for k in range(int((starts[-1] - starts[0]) * 2))]
    return (sum(e16) / len(e16)) / ((sum(e8) / len(e8)) or 1.) if e8 else 0.


def limit_sixteenths(taps, starts, st, most=None):
    """Hard stays music first: at most `most` taps a bar on the e or a of a beat (16th positions),
    3 for most songs and up to 6 where the song itself is a 16th groove (funk). A busier bar drops
    the ones where the music hits least, so 16ths stay where they matter and bars of sixteenths
    alternate with calmer bars (緩急)."""
    if most is None:
        d = sixteenth_drive(starts, st)
        most = min(6, 3 + max(0, int((d - .5) * 10)))
        if os.environ.get("ACE_SIX_LOG"):
            print(f"sixteenth-drive {d:.3f} most {most}", flush=True)
    by = {}
    for t in taps:
        by.setdefault(bar_of(starts, t), []).append(t)
    out = []
    for b, ts in by.items():
        six = [t for t in ts if not is_triplet(t) and abs(t % .5 - .25) < 1e-9]
        drop = set(sorted(six, key=lambda t: st(t))[:max(0, len(six) - most)])
        out += [t for t in ts if t not in drop]
    return sorted(out)


def dot_rhythms(taps, starts, strength, ok, sixteenths):
    """Dotted rhythms where the music has them. Beat, beat becomes dotted quarter, eighth (taps on
    t and t+1.5 instead of t and t+1) when the music hits harder on the off-beat than on the
    beat; with sixteenths, eighth, eighth becomes dotted eighth, sixteenth the same way. At most
    two changes a bar, never on beat 1."""
    out, by = [], {}
    for t in taps:
        by.setdefault(bar_of(starts, t), []).append(t)
    for b in range(len(starts) - 1):
        ts, end, n = set(by.get(b, [])), starts[b + 1], 0
        for t in sorted(ts):
            if n >= 2:
                break
            for a, c in ((1., 1.5), (.5, .75)) if sixteenths else ((1., 1.5),):
                x, y = t + a, t + c
                if t % a == 0 and x in ts and y < end and y not in ts and not any(t < u < x for u in ts) \
                        and (x + .5 >= end or x + .5 in ts or a == .5) and ok(y) and strength(y) >= 1.1 * strength(x):
                    ts.discard(x); ts.add(y); n += 1
                    break
        out += sorted(ts)
    return out


def fill_rests(taps, starts, st, ok, grid, count, floor=0.):
    """Where the melody stops for two bars or more while the band keeps playing, the chart would
    rest for whole bars (up to 20+), also through a long intro. Give those bars taps on the band's
    strongest spots: beat 1 and the next strongest positions on `grid`, `count` in a 4/4 bar.
    Single empty bars, the first bar and near-silent bars stay as rests. When the whole level has
    fewer than `floor` taps a bar, every bar is topped up to `count` the same way."""
    by = {}
    for t in taps:
        by.setdefault(bar_of(starts, t), []).append(t)
    nb = len(starts) - 1
    tops = [max((st(starts[b] + k * grid) for k in range(int(round((starts[b + 1] - starts[b]) / grid)))), default=0.)
            for b in range(nb)]
    loud = float(np.median(tops)) if tops else 0.
    empty = [b for b in range(1, nb) if not by.get(b)]
    es = set(empty)
    out = list(taps)
    sparse = len(taps) < floor * nb  # the melody gives too few taps for the level: top every bar up
    for b in (range(1, nb) if sparse else empty):
        if not sparse and b - 1 not in es and b + 1 not in es:
            continue
        s0, size = starts[b], starts[b + 1] - starts[b]
        pos = [s0 + k * grid for k in range(int(round(size / grid))) if ok(s0 + k * grid)]
        if not pos:
            continue
        top = max(st(t) for t in pos)
        if top <= 0 or top < .3 * loud:
            continue
        cand = sorted((t for t in pos if st(t) >= .3 * top), key=lambda t: -st(t))
        have, need = set(by.get(b, [])), max(1, round(count * size / 4))
        if len(have) >= need:
            continue
        pick = [s0] if s0 in pos and s0 not in have else []
        cand = [t for t in cand if t not in have]
        for t in cand:
            if len(have) + len(pick) >= need:
                break
            if t not in pick:
                pick.append(t)
        out += pick
    return sorted(out)


def diversify(taps, starts, st, ok, grid, share=.15):
    """No rhythm all over the song: once a bar's taps repeat a rhythm that already fills `share` of
    the song's bars (at least twice), its weakest tap other than beat 1 moves to the strongest free
    spot on `grid` (by the band's attacks `st`) that makes a rhythm not yet used that often."""
    by = {}
    for t in taps:
        by.setdefault(bar_of(starts, t), []).append(t)
    nb = len(starts) - 1
    limit = max(2, int(share * nb))
    used, out = {}, []
    for b in range(nb):
        s0, size = starts[b], starts[b + 1] - starts[b]
        ts = sorted(by.get(b, []))
        key = lambda xs: (round(size, 3),) + tuple(round(t - s0, 3) for t in xs)
        if ts and used.get(key(ts), 0) >= limit:
            free = [s0 + k * grid for k in range(int(round(size / grid)))]
            free = [t for t in free if t not in ts and ok(t)]
            movable = sorted((t for t in ts if t != s0), key=st)
            best = None
            if free and movable:
                top = max(st(t) for t in free) or 1.
                for weak in movable[:2]:
                    for t in sorted((t for t in free if st(t) >= .25 * top), key=lambda t: -st(t)):
                        alt = sorted(set(ts) - {weak} | {t})
                        if used.get(key(alt), 0) < limit:
                            best = alt
                            break
                    if best:
                        break
            if best:
                ts = best
        if ts:
            used[key(ts)] = used.get(key(ts), 0) + 1
        out += ts
    return out


# Drum grooves, kick (K) and snare (S) on a 16th grid of one 4/4 bar (0 = beat 1, 4 = beat 2, ...),
# with ghost notes (G) and hi-hat/off-beat accents (H). From ドラム・マガジン「“煩悩の数”だけリズム・
# パターン108」(Rock, Pops, Funk & Jam, World, Traditional). A chart line is the groove's K+S: what a
# drummer feels as the rhythm; G and H only on the hardest charts, where the recording plays them.
GROOVES = {
    "eight":     dict(K=(0, 8, 10), S=(4, 12)),                     # 8ビートの基本
    "golden":    dict(K=(0, 6, 8), S=(4, 12)),                      # Pops 01 ゴールデン・リズム
    "rock03":    dict(K=(0, 2, 6, 8, 10, 14), S=(4, 12)),           # Rock 03 バス・ドラム連打
    "rock14":    dict(K=(0, 8, 10), S=(4, 12), H=(6, 14)),          # Rock 14
    "rock14b":   dict(K=(0, 8, 11, 14), S=(4, 12)),                 # Rock 14 2小節目
    "rock17":    dict(K=(0, 6, 9, 11, 14), S=(4, 12)),              # Rock 17 16分ウラのバス・ドラム
    "shake":     dict(K=(0, 10), S=(4, 7, 12)),                     # Rock 11 シェイク
    "shake2":    dict(K=(0, 2, 10), S=(4, 7, 12), G=(9,)),          # Rock 11 2小節目
    "four":      dict(K=(0, 4, 8, 12), S=(4, 12), H=(2, 6, 10, 14)),  # Pops 02 ディスコ
    "tresillo":  dict(K=(0, 6, 12), S=(4, 12)),                     # 3-3-2
    "motown":    dict(K=(0, 6), S=(4, 12), H=(1, 2, 3)),            # Pops 04 モータウン
    "halftime":  dict(K=(0, 3, 10), S=(8,), H=(4, 12)),             # Pops 07 / Rock 08 ハーフタイム
    "funk01":    dict(K=(0, 10), S=(4, 12), G=(2, 6, 9, 14)),       # Funk & Jam 01
    "funk02":    dict(K=(0, 2, 7, 10), S=(4, 12), G=(6, 14)),       # Funk & Jam 02
    "drummer":   dict(K=(0, 2, 10, 13), S=(4, 7, 12), G=(9, 15)),   # Funk & Jam 03 ファンキー・ドラマー
    "sweat":     dict(K=(0, 8, 10), S=(4, 7), G=(14,)),             # Funk & Jam 04 コールド・スウェット
    "boombap":   dict(K=(0, 7, 10), S=(4, 12)),                     # Funk & Jam 16 系
    "onedrop":   dict(K=(8,), S=(8,), X=(2, 6, 10, 14), N=(2, 6, 8, 10, 14)),            # レゲエ（ワンドロップ）
    "rockers":   dict(K=(0, 4, 8, 12), S=(8,), X=(2, 6, 10, 14), N=(0, 2, 6, 10, 14)),
    "ska":       dict(K=(0, 8), S=(4, 12), X=(2, 6, 10, 14), N=(0, 2, 6, 10, 14)),  # World 07 / Pops 11 ウラ打ち
    "partido":   dict(K=(0, 5, 7, 12, 14), S=(2, 9)),               # World 04 パルチード・アルト
    "bossa_a":   dict(K=(0, 6, 8, 14), S=(0, 6, 12)),               # World 06 ボサノヴァ（クラーベ1小節目）
    "bossa_b":   dict(K=(0, 6, 8, 14), S=(4, 10)),                  # 　　〃　（2小節目）
    "songo":     dict(K=(3, 6, 11, 14), S=(4, 10, 15), G=(2, 8)),   # World 03 ソンゴ
    "train":     dict(K=(0, 8), S=(0, 2, 4, 6, 8, 10, 12, 14)),     # Traditional 06 トレイン・ビート
    "march":     dict(K=(0, 8), S=(4, 12, 13, 14)),                 # マーチ：2拍目と4拍目、ロール
    "march2":    dict(K=(0, 8), S=(4, 6, 12, 14)),
    "march3":    dict(K=(0, 8), S=(2, 6, 10, 12, 13, 14)),          # オフビートの刻みとロール
    "march4":    dict(K=(0, 6, 8), S=(4, 12, 14, 15)),
}
GENRE_GROOVES = {
    "pop": ("golden", "eight", "four", "shake", "tresillo", "motown"),
    "rock": ("eight", "rock03", "rock14", "rock14b", "rock17", "shake", "shake2", "golden", "halftime"),
    "funk": ("funk01", "funk02", "drummer", "sweat", "shake", "shake2", "rock17"),
    "electro": ("four", "eight", "tresillo", "shake", "rock17"),
    "chiptune": ("four", "eight", "golden", "rock03"),
    "citypop": ("golden", "shake", "funk02", "tresillo", "eight", "motown"),
    "latin": ("tresillo", "partido", "songo", "bossa_a", "four"),
    "samba": ("partido", "tresillo", "songo"),
    "bossa": ("bossa_a", "bossa_b", "partido"),
    "reggae": ("onedrop", "rockers", "ska"),
    "ska": ("ska", "four", "rockers"),
    "hiphop": ("boombap", "drummer", "halftime", "funk02", "golden"),
    "fusion": ("funk01", "funk02", "shake2", "partido", "rock17", "songo"),
    "march": ("march", "march2", "march3", "march4", "eight"),
    "ballad": ("halftime", "golden", "eight", "tresillo"),
}


def groove_taps(starts, bands, ok, genre, level, strength, phrase=4, melody=()):
    """A chart that follows this recording's own drum groove. For each phrase (four bars) the groove
    from the library (the genre's first, then all others) that best fits the recording's kick and
    snare attacks is the skeleton; hits it has that this song never plays are dropped, and the
    positions this song plays in most bars of the phrase are added, so every song gets its own
    line. The answer bar of each pair varies, a bar with a strong accent keeps it, and the phrase
    ends in a fill. level: normal = eighth grid, at most five hits; hard = 16ths; perc = also the
    ghost notes and the hi-hat figure the recording repeats."""
    own = GENRE_GROOVES.get(genre)
    if not own:
        return None
    names = list(own) + [n for n in GROOVES if n not in own]
    kick, snare, hat = bands["kick"], bands["snare"], bands["hat"]
    nb = len(starts) - 1
    if any(starts[i + 1] - starts[i] != 4 for i in range(nb)):
        return None
    tops = {b: sorted(max(f(starts[i] + q / 4) for q in range(16)) for i in range(nb))[nb // 2] or 1.
            for b, f in (("k", kick), ("s", snare), ("h", hat))}
    K = [[kick(starts[i] + q / 4) / tops["k"] for q in range(16)] for i in range(nb)]
    S = [[snare(starts[i] + q / 4) / tops["s"] for q in range(16)] for i in range(nb)]
    H = [[hat(starts[i] + q / 4) / tops["h"] for q in range(16)] for i in range(nb)]

    def fit(name, i):
        g, sc = GROOVES[name], (0. if name in own else -.6)  # the genre's own grooves first
        for q in range(16):
            k, s_ = K[i][q], S[i][q]
            sc += (k - .45) if q in g["K"] else -max(0., k - .7)
            sc += (s_ - .45) if q in g["S"] else -max(0., s_ - .7)
        return sc

    def med(rows, bars, q):
        v = sorted(rows[i][q] for i in bars)
        return v[len(v) // 2]

    def song_line(name, bars):
        """The groove as this song plays it over these bars: a set of 16th positions."""
        g = GROOVES[name]
        core = set(g["K"]) | set(g["S"]) | set(g.get("X", ()))
        mk = {q: med(K, bars, q) for q in range(16)}
        ms = {q: med(S, bars, q) for q in range(16)}
        qs = {q for q in core if q == 0 or max(mk[q], ms[q]) > .2}
        if level != "perc":  # the skeleton: beat 1, the snare and the style's off-beats
            qs = {q for q in qs if q == 0 or q in g["S"] or q in g.get("X", ()) or mk[q] > .8}
        add = sorted((q for q in range(16) if q not in qs and q % 4 and max(mk[q], ms[q]) > .75),
                     key=lambda q: -max(mk[q], ms[q]))
        qs |= set(add[:1])  # the song's own recurring syncopation
        if level == "perc":
            qs |= {q for q in g.get("G", ()) if ms[q] > .3}
        return qs

    mel = {}
    for t in melody:
        i = int((t + 1e-9) // 4)
        if 0 <= i < nb:
            mel.setdefault(i, set()).add(round((t - starts[i]) * 4))
    cap = {"normal": 5, "hard": 7, "perc": 10}[level]

    def bar_line(qs, i):
        anchor = set(qs)
        qs = anchor | {q for q in mel.get(i, ()) if 0 <= q < 16 and (level != "normal" or q % 2 == 0)}
        acc = max((q for q in range(16) if q not in qs), key=lambda q: max(K[i][q], S[i][q]), default=None)
        if acc is not None and max(K[i][acc], S[i][acc]) > 1.15:
            qs.add(acc)  # this bar's own accent
        if level == "normal":
            qs = {q for q in qs if q % 2 == 0}
        for q in sorted((q for q in qs if q and q not in anchor), key=lambda q: max(K[i][q], S[i][q])):
            if len(qs) <= cap:
                break
            qs.discard(q)  # past the level's density the weakest melody notes go
        return qs

    taps, used = [], []
    for p0 in range(0, nb, phrase):
        bars = list(range(p0, min(nb, p0 + phrase)))
        main = max(names, key=lambda nm: sum(fit(nm, i) for i in bars))
        second = max((x for x in names if x != main), key=lambda nm: sum(fit(nm, i) for i in bars))
        used.append(main)
        odd = [i for i in bars if (i - p0) % 2 == 1] or bars
        even = [i for i in bars if (i - p0) % 2 == 0]
        lines = {"main": song_line(main, even), "odd": song_line(main, odd),
                 "second": song_line(second, odd)}
        for i in bars:
            qs = lines["main"]
            if (i - p0) % 2 == 1:
                qs = lines["second"] if sum(fit(second, j) for j in odd) >= sum(fit(main, j) for j in odd) - .8 \
                    else lines["odd"]
            qs = bar_line(qs, i)
            last = i == bars[-1] and len(bars) == phrase
            b0 = starts[i]
            taps += [b0 + q / 4 for q in sorted(qs) if (q < 8 or not last or level == "normal") and ok(b0 + q / 4)]
            if last and level != "normal":  # the fill: beats 3-4, from the rhythm cells
                cells = [c for c in _perc_cells(True) if len(c) >= (4 if level == "perc" else 3)]
                h0 = b0 + 2
                top = max(strength(h0 + q / 4) for q in range(8)) or 1.
                c = max(cells, key=lambda c: sum(strength(h0 + t) / top - .3 for t in c))
                taps += [h0 + t for t in c if ok(h0 + t)]
    if level == "hard" and os.environ.get("ACE_GROOVE_LOG"):
        print("groove", genre, " ".join(used), flush=True)
    have = {int((t + 1e-9) // 4) for t in taps}
    taps += [starts[i] for i in range(nb) if i not in have and ok(starts[i])]
    return sorted(set(round(t, 6) for t in taps))


def level_charts(melody_taps, n, bpm, audible=None, strength=None, drums=None, straight=True, triplets=True,
                 bands=None, genre=None, hold=None):
    """Charts for the levels; `n` is a bar count (4/4) or a list of bar starts. With `drums` (the
    full-mix attacks) Hard is made denser and a パーカス (perc) chart is added."""
    starts = bar_starts(n)
    taps = level_taps(melody_taps, bpm, audible, strength, starts)
    if strength is not None:
        ok = audible or (lambda t: True)
        fs = drums or strength
        for k, grid, count, floor in (("easy", 1, 2, 1.5), ("normal", .5, 3, 2.2), ("hard", .5, 4, 0.)):
            if k in taps:
                taps[k] = fill_rests(taps[k], starts, fs, ok, grid, count, floor)
        if drums is not None:
            six = straight and 15 / bpm >= .1
            trip = triplets and straight and 20 / bpm >= .1
            cells = _perc_cells(six, TRIPLET_BEAT_CELLS if trip else ())
            eighth = [c for c in _perc_cells(False, TRIPLET_BEAT_CELLS[1:] if trip else ())
                      if all(t % .5 == 0 or is_triplet(t) for t in c)]
            plain = [c for c in _perc_cells(False) if all(t % .5 == 0 for t in c)]
            # Easy: quarters and a few eighths, from the same cells
            taps["easy"] = cell_taps(starts, drums, ok, plain, .6, taps["easy"], offbeat=.02, max_hits=3, target=1.0)
            # the song's drum groove (ドラム・マガジンの108パターン, fitted to this recording) pulls the
            # cells toward its backbeat and syncopations, and each phrase leans on the one before
            gv = (groove_taps(starts, bands, ok, genre, "hard", drums) or ()) if bands is not None and straight else ()
            echo = .35 if gv else 0.
            # Normal and Hard bounce: dictionary cells led by the melody and the band, off-beats favoured
            taps["normal"] = cell_taps(starts, drums, ok, eighth, .5, taps["normal"], offbeat=.1, max_hits=3, target=1.1,
                                       groove=gv, echo=echo)
            taps["hard"] = cell_taps(starts, drums, ok, cells, .45, taps["hard"], offbeat=.1, max_hits=5, dotted=.25,
                                     target=2.4, groove=gv, echo=echo, rest16=.3 if six else 0.)
            taps["perc"] = percussion_taps(starts, drums, ok, bpm, straight, triplets, groove=gv, echo=echo)
        groove = set()
        for k in ("easy", "normal", "hard", "perc"):
            if k in taps and k not in groove:
                st = drums if k in ("hard", "perc") and drums else strength
                taps[k] = dot_rhythms(taps[k], starts, st, ok, k in ("hard", "perc") and straight and 15 / bpm >= .075)
        for k, step in (("easy", 1), ("normal", .5), ("hard", .5), ("perc", .25 if straight else .5)):
            if k in taps and k not in groove:
                taps[k] = vary_runs(taps[k], starts, drums if k == "perc" and drums else strength, step, audible)
        for k, grid in (("easy", 1), ("normal", .5)):
            if k in taps and k not in groove:
                taps[k] = diversify(taps[k], starts, drums or strength, ok, grid)
        if "hard" in taps:
            taps["hard"] = limit_sixteenths(taps["hard"], starts, drums or strength)
    return {k: tap_bars(keep_triplets(v), starts, .25 if k in ("hard", "perc") else .5,
                        hold if k in ("hard", "perc") else None) for k, v in taps.items()}


ACE_TAIL = 6.  # seconds of the song kept after the last charted bar, for its own ending


def render(wav, mp3, offset, seconds, tail=ACE_TAIL):
    """Shift so score time 0 is at 0 s, trim to the chart plus `tail` seconds (the last two fade
    out), normalise the peak. The tail keeps the song's own ending for the game to fade."""
    pre = f"adelay={int(round(-offset * 1000))}:all=1," if offset < 0 else ""
    start = f"-ss {offset:.4f} " if offset > 0 else ""
    with tempfile.TemporaryDirectory() as tmp:
        mid = Path(tmp) / "shifted.wav"
        cmd = ["ffmpeg", "-v", "error", "-y"] + start.split() + ["-i", str(wav), "-af",
               f"{pre}apad", "-t", f"{seconds + tail:.4f}", str(mid)]
        subprocess.run(cmd, check=True)
        _, peak = probe(mid)
        gain = min(4., .85 / max(peak, 1e-6))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mid), "-af",
                        f"volume={gain:.6f},afade=t=out:st={seconds + max(0., tail - 2):.4f}:d={min(2., tail)}",
                        "-c:a", "libmp3lame", "-b:a", "192k", str(mp3)], check=True)
    dur, peak = probe(mp3)
    if not seconds - .04 <= dur <= seconds + tail + 1 or not .002 < peak < .95:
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


def convert(run, title, out, bars=48, min_bars=24, genre="pop", desc="AI作曲（ACE Music・試作）", icon="🎧",
            min_ratio=1.5):
    """Make the stages and the mp3 for one run. Returns (stages, tracks, mp3 path, report).

    Uses up to `bars` bars (the whole song, as a rule), fewer (down to `min_bars`) when the score or
    audio is shorter; the game picks where to end (after a chorus) and fades the rest.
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


def loudness_curve(audio, rate=11025, hop=512):
    """Loudness (dB) and brightness (dB of the signal's slope, which weighs highs) per frame, and the
    frame times. Kept in ACE_AUDIO_CACHE like drum_bands."""
    st_ = Path(audio).stat()
    key = hashlib.sha1(f"loud1 {Path(audio).resolve()} {st_.st_size} {st_.st_mtime} {rate} {hop}".encode()).hexdigest()
    cache = Path(os.environ.get("ACE_AUDIO_CACHE", Path.home() / ".cache/beat-paradise-audio")) / f"{key}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["loud"], z["bright"], z["times"]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    k = len(y) // hop
    fr = y[:k * hop].reshape(k, hop)
    loud = 10 * np.log10((fr ** 2).mean(1) + 1e-9)
    d = np.diff(y[:k * hop + 1]).reshape(k, hop) if len(y) > k * hop else np.diff(np.append(y, 0.)).reshape(k, hop)
    bright = 10 * np.log10((d ** 2).mean(1) + 1e-10)
    times = (np.arange(k) + .5) * hop / rate
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, loud=loud, bright=bright, times=times)
    return loud, bright, times


def climax_bar(audio, starts, p, zero, lead, end, before=4, span=4):
    """The bar where the song's biggest lift starts: the next `span` bars are loud and bright, and
    much more so than the `before` bars ahead of it. Returns a bar index in lead..end, at least
    `before` bars after lead (there must be bars to play without a miss on the way in), and the
    bar where the lift ends (at least `span` bars later); or None."""
    loud, bright, times = loudness_curve(audio)
    def bar_mean(curve, j):
        a, b = zero + starts[j] * p, zero + starts[j + 1] * p
        sel = (times >= a) & (times < b)
        return float(curve[sel].mean()) if sel.any() else -90.
    bars = range(lead, end)
    lo = np.array([bar_mean(loud, j) for j in bars])
    br = np.array([bar_mean(bright, j) for j in bars])
    def robust(x):  # silence and fade-outs would swamp a plain z-score
        m = np.median(x)
        return np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + .5), -3, 3)
    s = robust(lo) + robust(br)
    best, at = None, None
    for i in range(max(before, len(s) // 4), len(s) - span + 1):  # the opening's band entry is no climax
        a, b = s[i:i + span].mean(), s[i - before:i].mean()
        score = a + .7 * (a - b) + .3 * i / len(s)
        if best is None or score > best:
            best, at = score, i
    if at is None:
        return None
    # the lift lasts while the bars stay near its opening level; a one-bar dip does not end it
    level, j = s[at:at + span].mean() - 1., at + span
    while j < len(s) and (s[j] >= level or (j + 1 < len(s) and s[j + 1] >= level)):
        j += 1
    return lead + at, lead + j
