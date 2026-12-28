import sys, collections
sys.path.insert(0, __import__("os").environ.get("SKYTNT_CODE", "skytnt-code"))
import MIDI
for f in sys.argv[1:]:
    sc = MIDI.midi2score(open(f, "rb").read()); tpq = sc[0]
    notes = [e for tr in sc[1:] for e in tr if e[0] == "note"]
    tempo = [e for tr in sc[1:] for e in tr if e[0] == "set_tempo"]
    us = tempo[0][2] if tempo else 500000
    end = max(n[1] + n[2] for n in notes)
    secs = end / tpq * us / 1e6
    by = collections.Counter(n[3] for n in notes)
    # melody: highest non-drum note per onset in the channel with most notes in high register
    cands = {}
    for ch in by:
        if ch == 9: continue
        ns = [n for n in notes if n[3] == ch]
        cands[ch] = sum(n[4] for n in ns) / len(ns)
    mel_ch = max(cands, key=cands.get)
    on = {}
    for n in notes:
        if n[3] == mel_ch: on[n[1]] = max(on.get(n[1], 0), n[4])
    p = [on[k] for k in sorted(on)]
    iv = [abs(b - a) for a, b in zip(p, p[1:])]
    k = len(iv) or 1
    print(f"{f}: {secs:.0f}s bars~{end/tpq/4:.0f} notes={len(notes)} ch={dict(sorted(by.items()))} melody ch{mel_ch} n={len(p)} "
          f"repeat={sum(i==0 for i in iv)/k:.0%} step={sum(1<=i<=2 for i in iv)/k:.0%} leap={sum(i>=5 for i in iv)/k:.0%}")
