"""Rebalance a generated MIDI: lead forward, strings and piano back, thin the low-mid pile-up."""
import sys
sys.path.insert(0, __import__("os").environ.get("SKYTNT_CODE", "skytnt-code"))
import MIDI
GAIN = {0: 0.8, 1: 0.95, 2: 0.6, 3: 1.15}
src, dst = sys.argv[1], sys.argv[2]
sc = MIDI.midi2score(open(src, "rb").read())
out = [sc[0]]
for tr in sc[1:]:
    t2 = []
    for e in tr:
        if e[0] == "note" and e[3] in GAIN:
            e = list(e)
            # strings below C4 only muddy the bass; move them up an octave
            if e[3] == 2 and e[4] < 60: e[4] += 12
            e[5] = max(1, min(127, int(e[5] * GAIN[e[3]])))
        t2.append(e)
    out.append(t2)
# a little reverb on the lead (CC91), less on the rest
out[1] = [["control_change", 0, 3, 91, 60], ["control_change", 0, 2, 91, 50], ["control_change", 0, 0, 91, 30]] + out[1]
open(dst, "wb").write(MIDI.score2midi(out))
