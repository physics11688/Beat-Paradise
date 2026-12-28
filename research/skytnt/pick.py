"""Score generated candidates and pick the most natural one per song.

    python research/skytnt/pick.py CANDIDATE.mid ... [--json]

Score (higher is better), all from the lead (channel 3) and its backing:
  - melody density: notes per bar near 4.5 (2-8 is fine; empty bars cost)
  - steps (1-2 semitones) share near 0.5; leaps (5+) above 0.2 and repeats above 0.25 cost
  - half-step clashes between lead and backing (share of overlapping time) cost heavily
  - an accompaniment that dies out (piano+bass+strings per bar) costs
Names group as <song>_s<seed>_<n>.mid; the best of each group is reported.
"""
import collections, json, os, re, sys
sys.path.insert(0, os.environ.get("SKYTNT_CODE", "skytnt-code"))
import MIDI  # noqa: E402


def features(path, bars=32):
    sc = MIDI.midi2score(open(path, "rb").read())
    tpq = sc[0]
    ns = [e for tr in sc[1:] for e in tr if e[0] == "note"]
    lead = {}
    for n in ns:
        if n[3] == 3:
            lead[n[1]] = max(lead.get(n[1], 0), n[4])
    on = sorted(lead)
    p = [lead[t] for t in on]
    iv = [abs(b - a) for a, b in zip(p, p[1:])] or [0]
    per_bar = collections.Counter(t // (4 * tpq) for t in on)
    back = collections.Counter(n[1] // (4 * tpq) for n in ns if n[3] in (0, 1, 2))
    pitched = sorted((n for n in ns if n[3] != 9), key=lambda e: e[1])
    tot = bad = 0
    for i, a in enumerate(pitched):
        for b in pitched[i + 1:]:
            if b[1] >= a[1] + a[2]:
                break
            if 3 not in (a[3], b[3]) or a[3] == b[3] or a[4] == b[4]:
                continue
            ov = min(a[1] + a[2], b[1] + b[2]) - b[1]
            tot += ov
            bad += ov * (abs(a[4] - b[4]) % 12 in (1, 11))
    k = len(iv)
    return dict(
        notes_per_bar=len(on) / bars,
        empty_bars=sum(per_bar[b] == 0 for b in range(4, bars)),
        step=sum(1 <= i <= 2 for i in iv) / k,
        leap=sum(i >= 5 for i in iv) / k,
        repeat=sum(i == 0 for i in iv) / k,
        clash=bad / max(tot, 1),
        thin_backing=sum(back[b] < 4 for b in range(bars)),
    )


def score(f):
    s = 0.
    s -= abs(f["notes_per_bar"] - 4.5) * 0.6
    s -= f["empty_bars"] * 0.35
    s -= abs(f["step"] - 0.5) * 4
    s -= max(0, f["leap"] - 0.2) * 6
    s -= max(0, f["repeat"] - 0.25) * 6
    s -= f["clash"] * 150
    s -= f["thin_backing"] * 0.4
    return round(s, 3)


def main():
    paths = [a for a in sys.argv[1:] if a.endswith(".mid")]
    groups = collections.defaultdict(list)
    for path in paths:
        f = features(path)
        name = os.path.basename(path)
        song = re.sub(r"_s\d+_\d+\.mid$", "", name)
        groups[song].append((score(f), name, f))
    best = {}
    for song, rows in sorted(groups.items()):
        rows.sort(reverse=True)
        print(song)
        for sc_, name, f in rows:
            print(f"  {sc_:7.2f} {name:32s} " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in f.items()))
        best[song] = dict(file=rows[0][1], score=rows[0][0], **rows[0][2])
    if "--json" in sys.argv:
        print(json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
