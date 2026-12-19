"""Recompose the melody of every catalog song with larger, learned-scored changes.

    python research/jpop/catalog_recompose.py --models result --jsmel result/jsmel.json \
        --out recomposed [--songs 1,4,7] [--install .]

For each song in tools/audio-score.json the lead line (channel 2) is the seed.
Key and chord tones come from the song's own backing, so any genre works.
Each 4-bar window is rewritten by 8-18 coherent edits (re-pitch, diatonic
sequence, inversion, split, merge, passing note, anticipation); candidates
must change at least 40% of the notes and are ranked by the RWC integrity
ranker and the JSMel contour model plus a reward for change. Windows that
repeat an earlier window (a returning chorus) reuse its new melody, moved to
the same pitch. Strong-beat notes stay chord tones, leaps stay within 9
semitones, the last note stays the same, and the note count stays close to
the original so the chart keeps its difficulty.

--install rewrites the game in place: the lead events in
tools/audio-score.json, each stage's chart in docs/index.html (taps on the new
onsets) and a new recording in docs/audio, replacing the old one.

The scoring models are CC BY-NC research models and the scores do not measure
listening quality: keep the result off public releases until it is reviewed.
"""
import argparse, json, random, re, sys
from pathlib import Path
import numpy as np
import train
import jsmel_score
import game_song
from pop_generate import load_model

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 16  # beats (4 bars of 4/4)


# ---------- reading a song ----------

def lead_of(row):
    """The melody: one note per onset. Where the lead plays a double stop (Pocket
    Funk), the top note is the melody and the lower ones are dropped."""
    top = {}
    for c, t, n, d, v in row["events"]:
        if c == 2 and (t not in top or n > top[t][1]):
            top[t] = (t, n, d, v)
    return [top[t] for t in sorted(top)]


def scale_of(row):
    """The seven pitch classes the song uses most (duration-weighted, drums excluded)."""
    w = np.zeros(12)
    for c, t, n, d, v in row["events"]:
        if c != 9:
            w[n % 12] += d
    return set(int(i) for i in np.argsort(-w)[:7])


def chord_tones(row):
    """Pitch classes of the backing (channels 0/1) sounding in each half bar."""
    halves = row["bars"] * 2
    w = np.zeros((halves, 12))
    for c, t, n, d, v in row["events"]:
        if c in (0, 1):
            for h in range(int(t // 2), min(halves, int(np.ceil((t + d) / 2)))):
                w[h, n % 12] += max(0., min(t + d, 2 * h + 2) - max(t, 2 * h))
    out, prev = [], set()
    for h in range(halves):
        cur = {i for i in range(12) if w[h, i] > 0 and w[h, i] >= .25 * w[h].max()} or prev
        out.append(cur); prev = cur
    return out


class Song:
    def __init__(self, row):
        self.row, self.bars = row, row["bars"]
        self.lead = lead_of(row)
        self.scale = scale_of(row)
        # Thin backings (a power chord, a bass note) get their diatonic third/fifth.
        self.tones = [t | {q for r in t for q in ((r + 3) % 12, (r + 4) % 12, (r + 7) % 12) if q in self.scale}
                      if len(t) < 3 else t for t in chord_tones(row)]
        ps = [n for _, n, _, _ in self.lead]
        self.lo, self.hi = min(ps) - 3, max(ps) + 3
        self.max_leap = max(9, max((abs(b - a) for a, b in zip(ps, ps[1:])), default=0))
        self.vel = int(np.median([v for *_, v in self.lead]))
        gates = [d / (b[0] - a[0]) for (a, b, d) in ((x, y, x[2]) for x, y in zip(self.lead, self.lead[1:])) if b[0] > a[0]]
        self.gate = float(np.clip(np.median(gates) if gates else .9, .5, 1.))

    def tone_set(self, t):
        return self.tones[min(len(self.tones) - 1, int(t // 2))]

    def window(self, s):
        return [(t, n, d) for t, n, d, _ in self.lead if s <= t < s + WINDOW]


# ---------- candidate edits ----------

def snap(p, pcs, up=True):
    """Nearest pitch at or beyond p whose pitch class is in pcs."""
    for k in range(12):
        q = p + (k if up else -k)
        if q % 12 in pcs:
            return q
    return p


def scale_step(p, steps, scale):
    q = p
    for _ in range(abs(steps)):
        q = snap(q + (1 if steps > 0 else -1), scale, steps > 0)
    return q


def edit(rng, notes, song, s):
    """One coherent edit on a window's notes (list of [t, p, d])."""
    n = len(notes)
    if n < 2:
        return
    k = rng.randrange(n)
    t, p, d = notes[k]
    op = rng.randrange(7)
    if op == 0:  # re-pitch to a chord tone (strong/long) or scale tone, near the old pitch
        pcs = song.tone_set(t) if (t % 2 == 0 or d >= 1) else song.scale | song.tone_set(t)
        choices = [q for q in range(p - 7, p + 8) if q != p and q % 12 in pcs and song.lo <= q <= song.hi]
        if choices:
            notes[k][1] = rng.choice(choices)
    elif op == 1:  # diatonic sequence: move a 1-2 beat group by 1-3 scale steps
        span = rng.choice((1, 2)); shift = rng.choice((-3, -2, -1, 1, 2, 3))
        for x in notes:
            if t <= x[0] < t + span:
                x[1] = scale_step(x[1], shift, song.scale)
    elif op == 2:  # inversion of a 2-beat group around its first note
        for x in notes:
            if t < x[0] < t + 2:
                x[1] = snap(2 * p - x[1], song.scale, x[1] < p)
    elif op == 3 and d >= .75:  # split into two notes, second a neighbour
        half = round(d / 2 * 4) / 4
        q = scale_step(p, rng.choice((-1, 1)), song.scale)
        notes[k][2] = half
        notes.insert(k + 1, [t + half, q, d - half])
    elif op == 4 and k + 1 < n:  # merge with the next note
        notes[k][2] = notes[k + 1][0] + notes[k + 1][2] - t
        del notes[k + 1]
    elif op == 5 and k + 1 < n:  # passing note into a gap or long note
        nt, nq = notes[k + 1][0], notes[k + 1][1]
        if nt - t >= 1 and abs(nq - p) >= 2:
            mid = nt - .5
            notes[k][2] = min(d, mid - t)
            notes.insert(k + 1, [mid, scale_step(p, 1 if nq > p else -1, song.scale), .5])
    elif op == 6 and k > 0 and t % 1 == 0:  # anticipation: arrive an eighth early
        prev = notes[k - 1]
        if t - .5 > prev[0] + .25 and t - .5 >= s:
            prev[2] = min(prev[2], t - .5 - prev[0])
            notes[k][0] = t - .5; notes[k][2] = d + .5


def tidy(notes, song, end):
    """Grid, order, gates and range; returns None when the window breaks a rule."""
    def fold(p):  # keep the pitch class, move by octaves into the song's range
        while p > song.hi: p -= 12
        while p < song.lo: p += 12
        return p
    notes = sorted([round(t * 4) / 4, fold(int(p)), d] for t, p, d in notes)
    out = []
    for i, (t, p, d) in enumerate(notes):
        nxt = notes[i + 1][0] if i + 1 < len(notes) else end
        if out and t <= out[-1][0]:
            return None
        ioi = nxt - t
        if ioi < .25 - 1e-9:
            return None
        out.append((t, p, round(max(.2, min(d, ioi * song.gate if d >= ioi else d)), 3)))
    return out


def valid(win, song, prev_pitch, last_of_song, orig_count, orig=frozenset()):
    ps = [p for _, p, _ in win]
    if not win or min(ps) < song.lo or max(ps) > song.hi:
        return False
    if not .75 * orig_count <= len(win) <= 1.3 * orig_count + 1:
        return False
    seq = ([prev_pitch] if prev_pitch is not None else []) + ps
    if any(abs(b - a) > song.max_leap for a, b in zip(seq, seq[1:])):
        return False
    for t, p, d in win:  # new strong-beat and long notes sit on the chord
        if (t % 2 == 0 or d >= 1) and p % 12 not in song.tone_set(t) and (t, p) not in orig:
            return False
    if last_of_song is not None and (win[-1][1], win[-1][0]) != last_of_song:
        return False
    return True


# ---------- scoring ----------

def arrays(win, song, s):
    p, t, d = (np.array(x, dtype=float) for x in zip(*win))
    tones = [song.tone_set(x) for x in t]
    return dict(p=p.astype(int), t=t - s, d=d, T=WINDOW, tones=tones, strong=abs((t - s) % 4) < .001)


def change(a, b):
    """Share of notes not kept at the same time and pitch."""
    sa, sb = {(t, p) for t, p, _ in a}, {(t, p) for t, p, _ in b}
    return 1 - len(sa & sb) / max(len(sa), len(sb))


# ---------- the song's own character ----------

def style(win, song):
    """Distributions that make a melody sound like its genre: interval size
    (repeat / step / skip / leap / large), onset position in the beat, time to
    the next note, and how often it sits on a chord tone."""
    ps = [p for _, p, _ in win]; ts = [t for t, _, _ in win]
    iv = np.abs(np.diff(ps)) if len(ps) > 1 else np.zeros(0)
    bins = lambda x, edges, n: np.bincount(np.digitize(x, edges), minlength=n)[:n] / max(1, len(x))
    ioi = np.diff(ts) if len(ts) > 1 else np.zeros(0)
    return dict(interval=bins(iv, [.5, 2.5, 4.5, 7.5], 5),
                onset=bins(np.array(ts) % 1, [.125, .375, .625], 4),  # onsets sit on the sixteenth grid
                ioi=bins(ioi, [.375, .625, .875, 1.25], 5),
                chord=np.mean([p % 12 in song.tone_set(t) for t, p, _ in win]) if win else 0.)


def style_distance(a, b):
    # Leaps and chord tones weigh double: they drifted most in testing.
    lw = np.array([1, 1, 1, 2, 2])
    return ((lw * np.abs(a["interval"] - b["interval"])).sum() + np.abs(a["onset"] - b["onset"]).sum()
            + .5 * np.abs(a["ioi"] - b["ioi"]).sum() + 2 * abs(a["chord"] - b["chord"]))


def recompose(row, w=None, jsmel=None, seed=1, population=4000, min_change=.4, change_weight=1.5,
              style_weight=3., learned_weight=0.):
    """learned_weight scales the RWC ranker and JSMel terms; they are off by
    default because both pulled every genre toward repeated notes and steps
    (a nursery-rhyme sound). The song's own style is the main criterion."""
    song = Song(row)
    whole = style([(t, p, d) for t, p, d, _ in song.lead], song)
    rng = random.Random(seed)
    out, report, done = [], [], {}
    last = song.lead[-1]
    for s in range(0, song.bars * 4, WINDOW):
        orig = song.window(s)
        if not orig:
            report.append(dict(window=s // 4 + 1, notes=0)); continue
        end = min(s + WINDOW, song.bars * 4)
        sig = tuple((t - s, p - orig[0][1], d) for t, p, d in orig)
        if sig in done:  # a returning section reuses its new melody
            src, shift = done[sig], orig[0][1] - done[sig][1]
            new = [(t - src[0] + s, p + shift, d) for t, p, d in src[2]]
            out += new
            report.append(dict(window=s // 4 + 1, reused_from=src[0] // 4 + 1, change=round(change(orig, new), 3)))
            continue
        prev_pitch = out[-1][1] if out else None
        last_note = (last[1], last[0]) if s <= last[0] < s + WINDOW else None
        local = style(orig, song)
        use_learned = learned_weight > 0 and w is not None and jsmel is not None
        if use_learned:
            base_v = train.vector(arrays(orig, song, s))
            lead_in = [(prev_pitch, out[-1][0], out[-1][2])] if out else []
            base_bits = jsmel.mean_bits(lead_in + [(p, t, d) for t, p, d in orig])
        # Best candidate per minimum-change tier: use the highest tier reached.
        tiers = (min_change, .3, .2)
        best = {m: None for m in tiers}; tried = 0
        kept = frozenset((t, p) for t, p, _ in orig)
        for _ in range(population):
            notes = [list(x) for x in orig]
            # Many edits per candidate so that plenty change 40% or more and the
            # style score, not the change threshold, picks the winner.
            for _ in range(rng.randint(8, 18)):
                edit(rng, notes, song, s)
            win = tidy(notes, song, end)
            if win is None or not valid(win, song, prev_pitch, last_note, len(orig), kept):
                continue
            ch = change(orig, win)
            if ch < tiers[-1]:
                continue
            tried += 1
            sw = style(win, song)
            # Half against this section of the original, half against the whole song.
            dist = .5 * style_distance(sw, local) + .5 * style_distance(sw, whole)
            integrity = familiar = 0.
            if use_learned:
                integrity = float(np.clip((train.vector(arrays(win, song, s)) - base_v) @ w, -1.25, 1.25))
                bits = jsmel.mean_bits(lead_in + [(p, t, d) for t, p, d in win])
                familiar = float(np.clip(base_bits - bits, -1, 1))
            score = (learned_weight * (.7 * integrity + .5 * familiar) - style_weight * dist
                     + change_weight * min(ch, .55))
            key = (score, repr(win))
            for m in tiers:
                if ch >= m and (best[m] is None or key > best[m][0]):
                    best[m] = (key, win, dict(style_distance=dist, integrity=integrity, jsmel=familiar, change=ch))
        found = next((best[m] for m in tiers if best[m] is not None), None)
        if found is None:  # nothing passed: keep the original window
            new, info = orig, dict(change=0., kept_original=True)
        else:
            new, info = found[1], found[2]
        done[sig] = (s, orig[0][1], new)
        out += new
        report.append(dict(window=s // 4 + 1, candidates=tried, **{k: round(v, 3) if isinstance(v, float) else v
                                                                 for k, v in info.items()}))
    whole = change([(t, p, d) for t, p, d, _ in song.lead], out)
    return out, dict(title=row["title"], bars=song.bars, notes_before=len(song.lead), notes_after=len(out),
                     change=round(whole, 3), windows=report)


# ---------- game files ----------

def to_bars(lead, bars):
    out = [[] for _ in range(bars)]
    for t, p, d in lead:
        b = int(t // 4)
        out[b].append((p, t - 4 * b, min(d, 4 * (b + 1) - t)))
    return out


def new_row(row, lead, vel, file):
    events = [e for e in row["events"] if e[0] != 2] + [[2, t, p, d, vel] for t, p, d in lead]
    events.sort(key=lambda e: (e[1], e[0], e[2]))
    return dict(row, events=events, file=file)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--jsmel", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--songs", help="comma-separated 1-based song numbers (default all)")
    ap.add_argument("--population", type=int, default=4000)
    ap.add_argument("--install", type=Path, metavar="ROOT", help="rewrite the game under this repository root")
    a = ap.parse_args()
    _, w = load_model(a.models / "rwc.json", "ranker", train.FEATURES)
    js = jsmel_score.Scorer.load(a.jsmel)
    score_path = ROOT / "tools/audio-score.json"
    data = json.loads(score_path.read_text(encoding="utf-8"))
    rows = data["tracks"]
    pick = [int(x) - 1 for x in a.songs.split(",")] if a.songs else range(len(rows))
    a.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for i in pick:
        row = rows[i]
        lead, rep = recompose(row, w, js, seed=i + 1, population=a.population)
        results[i] = (lead, rep)
        print(f"{i + 1:3d} {row['title'][:22]:22s} notes {rep['notes_before']:3d}->{rep['notes_after']:3d} "
              f"change {rep['change']:.0%}", flush=True)
    (a.out / "report.json").write_text(json.dumps([results[i][1] for i in pick], ensure_ascii=False, indent=1))
    (a.out / "leads.json").write_text(json.dumps({rows[i]["title"]: results[i][0] for i in pick}, ensure_ascii=False))
    if a.install:
        install(a.install, data, results, a.out)


def install(root, data, results, out):
    sys.path.insert(0, str(root / "tools"))
    from preview_composer import render
    from composer_ai import validate
    html_path, man_path = root / "docs/index.html", root / "docs/audio/manifest.json"
    html = html_path.read_text(encoding="utf-8")
    m = re.search(r"^const stages=(.*);$", html, re.M)
    stages = json.loads(m.group(1))
    catalog = [s for s in stages if s.get("source") != game_song.SOURCE]
    man = json.loads(man_path.read_text(encoding="utf-8"))
    rows = data["tracks"]
    for i, (lead, rep) in results.items():
        row, stage = rows[i], catalog[i]
        assert (row["title"], row["bpm"], row["bars"]) == (stage["title"], stage["bpm"], len(stage["bars"]))
        song = Song(row)
        file = f"v24-recomposed-track-{i + 1:03d}.mp3"
        nrow = new_row(row, lead, song.vel, file)
        bars = to_bars(lead, row["bars"])
        stage["bars"] = game_song.stage_bars(bars)
        game_song.check(bars, stage)
        validate(nrow, stage)
        track = next(t for t in man["tracks"] if t["title"] == row["title"] and t["bpm"] == row["bpm"])
        info = render(nrow, out / file)
        old = root / "docs/audio" / track["file"]
        (root / "docs/audio" / file).write_bytes((out / file).read_bytes())
        if old.name != file and old.exists() and sum(t["file"] == old.name for t in man["tracks"]) == 1:
            old.unlink()
        track.update(file=file, peak=info["peak"], rms=info["rms"], duration=info["duration"])
        rows[i] = nrow
        print("installed", i + 1, row["title"], flush=True)
    html = html[:m.start(1)] + json.dumps(stages, ensure_ascii=False, separators=(",", ":")) + html[m.end(1):]
    html_path.write_text(html, encoding="utf-8")
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "tools/audio-score.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
