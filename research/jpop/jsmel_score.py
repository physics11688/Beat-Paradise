"""Score original melodies with the JSMel interval-duration-rest model.

jsmel.py fits the model on 547 public-domain melodies familiar in Japan and
writes it to jsmel.json under "scorer". This module only reads those counts;
it never sees or stores a source melody. Lower bits per event means the
candidate's note-to-note motion (interval, note length, rest before the note)
is more typical of those songs. It says nothing about harmony or form and is
one weak preference among others, not a measure of quality.
"""
import json, math
from pathlib import Path

TICKS = 24  # ticks per JSMel duration unit, as in jsmel.py
START = 99  # "no previous interval": melody start, or after a rest of a beat or more
CONTOUR_MIX = 10


def contour_pairs(ev, unit_beats=1.):
    """(previous interval, interval) for each event; a long rest starts a new phrase."""
    prev, out = START, []
    for interval, _, rest in ev:
        if rest >= TICKS / unit_beats:  # rest of at least one beat
            prev = START
        out.append((prev, interval)); prev = interval
    return out


def event(interval, duration_units, rest_units):
    """One event in jsmel.py's alphabet (clipped exactly as in training)."""
    return (max(-24, min(24, int(interval))),
            min(192, max(1, round(duration_units * TICKS))),
            min(192, round(rest_units * TICKS)))


def events(notes, unit_beats):
    """notes: (pitch, onset_beats, duration_beats) in time order.

    The first note only sets the reference pitch, as in training."""
    out = []
    for (p, t, d), (q, u, e) in zip(notes, notes[1:]):
        gap = max(0., u - (t + d))
        out.append(event(q - p, e / unit_beats, gap / unit_beats))
    return out


class Scorer:
    def __init__(self, data):
        s = data["model"]["scorer"] if "model" in data else data["scorer"]
        self.unit_beats = float(s["duration_unit_beats"])
        if not self.unit_beats > 0:
            raise ValueError("invalid duration unit")
        self.alpha, self.mix = float(s["alpha"]), float(s["mix"])
        self.K = [int(k) for k in s["alphabet_sizes"]]
        self.total = int(s["events"])
        self.parts = [{int(k): int(v) for k, v in m.items()} for m in s["marginals"]]
        self.joint = {(int(a), int(b), int(c)): int(n) for a, b, c, n in s["joint"]}
        if self.total <= 0 or sum(self.joint.values()) != self.total:
            raise ValueError("inconsistent JSMel counts")
        self.melodies = int(s["melodies"])
        self.pairs = {(int(a), int(b)): int(n) for a, b, n in s["contour_pairs"]}
        self.after = {}
        for (a, _), n in self.pairs.items():
            self.after[a] = self.after.get(a, 0) + n

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def bits(self, ev):
        """-log2 probability of one event (joint model backed off to independent)."""
        p = math.prod((m.get(v, 0) + self.alpha) / (self.total + self.alpha * k)
                      for v, m, k in zip(ev, self.parts, self.K))
        q = (self.joint.get(ev, 0) + self.mix * p) / (self.total + self.mix)
        return -math.log2(q)

    def interval_bits(self, prev, interval):
        """-log2 P(interval | previous interval), backed off to P(interval)."""
        m = self.parts[0]
        p = (m.get(interval, 0) + self.alpha) / (self.total + self.alpha * self.K[0])
        q = (self.pairs.get((prev, interval), 0) + CONTOUR_MIX * p) / (self.after.get(prev, 0) + CONTOUR_MIX)
        return -math.log2(q)

    def mean_bits(self, notes, rhythm=False):
        """Mean bits per note. Default: pitch contour only (interval given the previous
        interval). rhythm=True: full interval-length-rest model, which penalizes the
        syncopated lengths of modern pop that are rare in JSMel's older songs."""
        ev = events(notes, self.unit_beats)
        if not ev:
            return 0.
        if rhythm:
            return sum(map(self.bits, ev)) / len(ev)
        cp = contour_pairs(ev, self.unit_beats)
        return sum(self.interval_bits(a, b) for a, b in cp) / len(cp)


def flatten(bars, start=0, beats_per_bar=4):
    """Bars of (pitch, beat-in-bar, duration) -> absolute (pitch, onset, duration)."""
    return [(p, (start + i) * beats_per_bar + t, d) for i, bar in enumerate(bars) for p, t, d in bar]
