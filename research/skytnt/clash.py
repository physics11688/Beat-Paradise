"""Share of overlapping pitched note time that forms a minor second / minor ninth / major seventh."""
import sys
sys.path.insert(0, __import__("os").environ.get("SKYTNT_CODE", "skytnt-code"))
import MIDI
for f in sys.argv[1:]:
    sc = MIDI.midi2score(open(f, "rb").read())
    ns = sorted([e for tr in sc[1:] for e in tr if e[0] == "note" and e[3] != 9], key=lambda e: e[1])
    tot = bad = lead_tot = lead_bad = 0
    for i, a in enumerate(ns):
        for b in ns[i + 1:]:
            if b[1] >= a[1] + a[2]: break
            ov = min(a[1] + a[2], b[1] + b[2]) - b[1]
            if ov <= 0 or a[4] == b[4]: continue
            d = abs(a[4] - b[4]) % 12
            x = d in (1, 11)
            tot += ov; bad += ov * x
            if 3 in (a[3], b[3]) and a[3] != b[3]:
                lead_tot += ov; lead_bad += ov * x
    print(f"{f}: clash {bad/max(tot,1):.1%} of overlaps, lead-vs-backing clash {lead_bad/max(lead_tot,1):.1%}")
