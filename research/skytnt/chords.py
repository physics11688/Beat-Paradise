"""Per-bar chord estimate (template match on non-drum notes) and melody stats."""
import sys, collections
sys.path.insert(0, __import__("os").environ.get("SKYTNT_CODE", "skytnt-code"))
import MIDI
N = "C C# D Eb E F F# G Ab A Bb B".split()
T = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "M7": [0, 4, 7, 11], "m7": [0, 3, 7, 10]}
def best(w):
    sc = []
    for r in range(12):
        for q, iv in T.items():
            s = sum(w[(r + i) % 12] for i in iv) - 0.5 * sum(w[k] for k in range(12) if (k - r) % 12 not in iv) - 0.1 * len(iv)
            sc.append((s, N[r] + q))
    return max(sc)[1] if sum(w) else "-"
for f in sys.argv[1:]:
    sc = MIDI.midi2score(open(f, "rb").read()); tpq = sc[0]
    notes = [e for tr in sc[1:] for e in tr if e[0] == "note" and e[3] != 9]
    bars = collections.defaultdict(lambda: [0.0] * 12)
    for n in notes:
        bars[n[1] // (4 * tpq)][n[4] % 12] += n[2] / tpq
    seq = [best(bars[b]) for b in range(max(bars) + 1)]
    gen = seq[4:]
    distinct = len(set(gen)); changes = sum(a != b for a, b in zip(gen, gen[1:]))
    print(f"{f}: bars={len(seq)} after-intro distinct={distinct} changes/bar={changes/max(1,len(gen)-1):.2f}")
    print("  ", " ".join(gen[:32]))
