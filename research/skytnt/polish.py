"""Give a generated MIDI more life before rendering (replaces mix.py for the polished renders).

    python research/skytnt/polish.py IN.mid OUT.mid [PLAN.json]

- Section dynamics from the plan: intro/A softer, B builds, choruses louder.
- Lead (ch 3): phrase arch over every two bars, accents on beats 1 and 3, near-legato
  (a note runs into the next one when the gap is short). Its onsets never move, so
  the chart stays in sync with the recording.
- Piano / strings / bass: beat-weighted velocities, tiny timing spread on piano and
  strings only, strings an octave up when they sit in the bass register.
- Drums: tight, a hi-hat accent pattern, crash on every section start and a snare
  fill in the last beat before it.
- Pan, reverb and chorus per part.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.environ.get("SKYTNT_CODE", "skytnt-code"))
import MIDI  # noqa: E402

SECTION_GAIN = {"intro": .82, "A": .86, "B": .95, "chorus": 1.06}
PART = {  # channel: (gain, pan, reverb, chorus)
    0: (.78, 44, 40, 10),   # piano, a bit left
    1: (.95, 64, 10, 0),    # bass
    2: (.62, 88, 70, 40),   # strings, a bit right
    3: (1.12, 64, 75, 20),  # lead
    9: (.95, 64, 30, 0),    # drums
}


def section_map(plan, bars):
    out = []
    if plan:
        for sec, _, chords in plan["sections"]:
            out += [sec] * len(chords.split())
    return (out + ["chorus"] * bars)[:bars]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    plan = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
    sc = MIDI.midi2score(open(src, "rb").read())
    tpq = sc[0]
    bar_t = 4 * tpq
    rng = np.random.RandomState(7)
    events = [e for tr in sc[1:] for e in tr]
    meta = [list(e) for e in events if e[0] != "note"]
    notes = [list(e) for e in events if e[0] == "note"]
    end = max(n[1] + n[2] for n in notes)
    bars = end // bar_t + 1
    secs = section_map(plan, bars)
    starts = [b for b in range(1, bars) if secs[b] != secs[b - 1] or (b % 8 == 0 and secs[b] == "chorus")]

    lead = sorted((n for n in notes if n[3] == 3), key=lambda n: n[1])
    for a, b in zip(lead, lead[1:]):  # near-legato for the lead
        gap = b[1] - (a[1] + a[2])
        if 0 < gap <= tpq // 2:
            a[2] = b[1] - a[1] - 20

    out = []
    for n in notes:
        _, t, d, ch, p, v = n
        if ch == 9:
            continue  # drums are rebuilt below with the same hits
        bar = t // bar_t
        pos = (t % bar_t) / tpq  # beats into the bar
        g = SECTION_GAIN.get(secs[min(bar, bars - 1)], 1.) * PART.get(ch, (1,))[0]
        beat_w = 1.08 if pos in (0, 2) else (1.0 if pos == int(pos) else .9)
        if ch == 3:
            phase = ((bar % 2) * 4 + pos) / 8  # 0..1 over a two-bar phrase
            beat_w *= .9 + .2 * np.sin(np.pi * phase)
        if ch == 2 and p < 60:
            p += 12
        if ch in (0, 2):
            t = max(0, t + int(rng.randint(-6, 7)))
        out.append(["note", t, d, ch, p, int(np.clip(v * g * beat_w, 20, 124))])

    drums = [n for n in notes if n[3] == 9]
    for _, t, d, ch, p, v in drums:
        pos = (t % bar_t) / tpq
        g = SECTION_GAIN.get(secs[min(t // bar_t, bars - 1)], 1.)
        if p in (42, 44, 46):  # hats: accent the beats, lighter off-beats
            v = 82 if pos == int(pos) else 58
        elif p in (35, 36):
            v = max(v, 108)
        elif p in (38, 40):
            v = max(v, 100)
        out.append(["note", t, d, 9, p, int(np.clip(v * g, 30, 126))])
    for b in starts:
        t0 = b * bar_t
        out.append(["note", t0, tpq, 9, 49, 112])
        out.append(["note", t0, tpq, 9, 36, 112])
        fill_start = t0 - tpq
        out = [n for n in out if not (n[3] == 9 and fill_start <= n[1] < t0 and n[4] in (38, 40, 42, 44, 46))]
        for k, tom in enumerate((38, 38, 45, 41)):
            out.append(["note", fill_start + k * tpq // 4, tpq // 4, 9, tom, 80 + 8 * k])

    ccs = []
    for ch, (_, pan, rev, cho) in PART.items():
        ccs += [["control_change", 0, ch, 10, pan], ["control_change", 0, ch, 91, rev], ["control_change", 0, ch, 93, cho]]
    track = sorted(meta + ccs + out, key=lambda e: e[1])
    open(dst, "wb").write(MIDI.score2midi([tpq, track]))


if __name__ == "__main__":
    main()
