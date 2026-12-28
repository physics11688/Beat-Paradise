"""Parse the ABC scores ACE Music V1 Flash writes (L:1/32, voices "Vocal" and "Ins").

    python research/acemusic/abc_score.py SCORE.abc

Returns per-voice note lists [(start_32nds, length_32nds, midi_pitch or None)] and chord
symbols [(start_32nds, "Am7")]. Only the subset the model writes is handled: notes with
accidentals ^ _ =, octave marks ' and ,, rests z, lengths as integers, ties -, bars |, Z.
Section comments (% verse) are kept as [(start_32nds, "verse")].
"""
import json, re, sys

BASE = {"C": 60, "D": 62, "E": 64, "F": 65, "G": 67, "A": 69, "B": 71}
TOKEN = re.compile(r'"([^"]*)"|([_^=]*)([A-Ga-gz])([\',]*)(\d*)(-?)|(\|)|(Z)')


def parse(text):
    voices, chords, sections = {}, [], []
    pos = {}
    cur = None
    key_acc = {}
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("%"):
            name = s.lstrip("% ").strip()
            if name:
                sections.append((max(pos.values(), default=0), name))
            continue
        m = re.match(r"V:\s*(\S+)", s)
        if m:
            cur = m.group(1)
            voices.setdefault(cur, [])
            pos.setdefault(cur, 0)
            if len(s) > m.end() and "clef" not in s and "name" not in s:
                s = s[m.end():]
            else:
                continue
        if re.match(r"^[A-Za-z]:", s) or cur is None:
            continue
        tie_open = False
        for tok in TOKEN.finditer(s):
            chord, acc, letter, octv, num, tie, bar, end = tok.groups()
            if chord is not None:
                if cur == "Vocal" or not any(c for c in chords if c[0] == pos[cur]):
                    chords.append((pos[cur], chord))
                continue
            if bar or end:
                continue
            n = int(num) if num else 1
            if letter == "z":
                voices[cur].append((pos[cur], n, None))
            else:
                p = BASE[letter.upper()] + (12 if letter.islower() else 0)
                p += 12 * octv.count("'") - 12 * octv.count(",")
                p += acc.count("^") - acc.count("_")
                if tie_open and voices[cur] and voices[cur][-1][2] == p:
                    st, ln, _ = voices[cur][-1]
                    voices[cur][-1] = (st, ln + n, p)
                else:
                    voices[cur].append((pos[cur], n, p))
                tie_open = bool(tie)
            pos[cur] += n
    chords.sort()
    return dict(voices=voices, chords=chords, sections=sections, length=max(pos.values(), default=0))


def tempo(text):
    m = re.search(r"Q:\s*1/4\s*=\s*(\d+)", text)
    return int(m.group(1)) if m else None


if __name__ == "__main__":
    t = open(sys.argv[1]).read()
    s = parse(t)
    notes = [n for n in s["voices"].get("Ins", []) if n[2] is not None]
    print(json.dumps(dict(bpm=tempo(t), bars=s["length"] / 32, ins_notes=len(notes),
                          vocal_notes=sum(n[2] is not None for n in s["voices"].get("Vocal", [])),
                          chords=len(s["chords"]), sections=s["sections"])))
