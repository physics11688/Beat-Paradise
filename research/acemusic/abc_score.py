"""Parse the ABC scores ACE Music V1 Flash writes (L:1/32, voices "Vocal" and "Ins").

    python research/acemusic/abc_score.py SCORE.abc

parse() returns per-voice notes [(start_32nds, length_32nds, midi_pitch or None)], chord symbols
[(start_32nds, "Am7")], sections [(start_32nds, "verse")], the bar length and total length in
32nds, and `bad_bars`: bars whose notes do not add up to the meter, a sign of notation this
parser does not understand. Callers should reject scores with bad bars.

Handled: accidentals ^ _ =, octave marks ' and ,, rests z/x, lengths n, /n, n/m and bare /,
ties -, chords [CEG] (top note kept), tuplets (3abc, broken rhythm > <, grace notes {..}
(skipped), decorations !..!, inline fields [K:..], bars | || |] :| |: and Z.
"""
import json, re, sys
from fractions import Fraction as F

BASE = {"C": 60, "D": 62, "E": 64, "F": 65, "G": 67, "A": 69, "B": 71}
NOTE = r"[_^=]*[A-Ga-gzx][',]*"
LEN = r"\d*(?:/+\d*)?"
TOKEN = re.compile(
    r'(?P<chordsym>"[^"]*")|(?P<deco>![^!]*!|\+[^+]*\+)|(?P<grace>\{[^}]*\})|(?P<field>\[[A-Za-z]:[^\]]*\])'
    r'|(?P<tuplet>\((?P<tn>\d)(?::\d*)*)|(?P<chord>\[(?P<cnotes>(?:' + NOTE + LEN + r')+)\](?P<clen>' + LEN + r'))'
    r'|(?P<note>(?P<n>' + NOTE + r')(?P<len>' + LEN + r'))(?P<broken>[<>]*)'
    r'|(?P<tie>-)|(?P<mrest>Z(?P<zn>\d*))|(?P<bar>:*\|[\]|:]*|\[\|)')
TUPLET_Q = {2: 3, 3: 2, 4: 3, 6: 2, 8: 3}


def length(s):
    if not s:
        return F(1)
    if "/" not in s:
        return F(int(s))
    num, _, den = s.partition("/")
    slashes = s.count("/")
    den = den.lstrip("/")
    return F(int(num) if num else 1, int(den) if den else 2 ** slashes)


def pitch(n):
    acc, letter, octv = re.match(r"([_^=]*)([A-Ga-gzx])([',]*)", n).groups()
    if letter in "zx":
        return None
    p = BASE[letter.upper()] + (12 if letter.islower() else 0)
    return p + 12 * octv.count("'") - 12 * octv.count(",") + acc.count("^") - acc.count("_")


def parse(text):
    meter = re.search(r"^M:\s*(\d+)(?:/(\d+))?", text, re.M)
    unit = re.search(r"^L:\s*1/(\d+)", text, re.M)
    scale = F(32, int(unit.group(1))) if unit else F(4)  # lengths in 32nds
    bar_len = F(32 * int(meter.group(1)), int(meter.group(2) or 4)) if meter else F(32)
    voices, chords, sections, pos = {}, [], [], {}
    bad, cur = set(), None
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("%"):
            name = s.lstrip("% ").strip()
            if name:
                sections.append((float(max(pos.values(), default=0)), name))
            continue
        m = re.match(r"V:\s*(\S+)", s)
        if m:
            cur = m.group(1)
            voices.setdefault(cur, [])
            pos.setdefault(cur, F(0))
            continue
        if s.startswith("<"):
            break  # the closing </abc> tag the model emits
        if re.match(r"^[A-Za-z]:", s) or cur is None:
            continue
        bar_start = pos[cur]
        tup_left, tup_mul, tie_open, carry = 0, F(1), False, F(1)
        vs = voices[cur]
        for tok in TOKEN.finditer(s):
            if tok.group("chordsym"):
                if cur == "Vocal" or not any(c[0] == float(pos[cur]) for c in chords):
                    chords.append((float(pos[cur]), tok.group("chordsym")[1:-1]))
                continue
            if tok.group("tuplet"):
                p = int(tok.group("tn"))
                tup_left, tup_mul = p, F(TUPLET_Q.get(p, 2), p)
                continue
            if tok.group("tie"):
                tie_open = True
                continue
            if tok.group("mrest"):
                pos[cur] += bar_len * int(tok.group("zn") or 1)
                bar_start = pos[cur]
                continue
            if tok.group("bar"):
                if pos[cur] - bar_start not in (0, bar_len):
                    bad.add((cur, int(bar_start // bar_len)))
                bar_start = pos[cur]
                continue
            if tok.group("chord"):
                ps = [pitch(n) for n in re.findall(NOTE, tok.group("cnotes"))]
                ps = [p for p in ps if p is not None]
                first = re.match(NOTE + "(" + LEN + ")", tok.group("cnotes")).group(1)
                ln = length(tok.group("clen")) * length(first)
                p, broken = (max(ps) if ps else None), ""
            elif tok.group("note"):
                p, ln, broken = pitch(tok.group("n")), length(tok.group("len")), tok.group("broken")
            else:
                continue
            ln = ln * scale * carry
            carry = F(1)
            if tup_left:
                ln *= tup_mul
                tup_left -= 1
            if broken:
                k = F(1, 2 ** len(broken))
                if broken[0] == ">":
                    ln, carry = ln * (2 - k), k
                else:
                    ln, carry = ln * k, 2 - k
            if p is not None and tie_open and vs and vs[-1][2] == p and vs[-1][0] + vs[-1][1] == float(pos[cur]):
                st, l0, _ = vs[-1]
                vs[-1] = (st, l0 + float(ln), p)
            else:
                vs.append((float(pos[cur]), float(ln), p))
            tie_open = False
            pos[cur] += ln
        if pos[cur] - bar_start not in (0, bar_len):
            bad.add((cur, int(bar_start // bar_len)))
    chords.sort()
    return dict(voices=voices, chords=chords, sections=sections, bar=float(bar_len),
                length=float(max(pos.values(), default=0)), bad_bars=sorted(bad))


def tempo(text):
    m = re.search(r"Q:\s*1/4\s*=\s*(\d+)", text)
    return int(m.group(1)) if m else None


if __name__ == "__main__":
    t = open(sys.argv[1]).read()
    s = parse(t)
    notes = [n for n in s["voices"].get("Ins", []) if n[2] is not None]
    print(json.dumps(dict(bpm=tempo(t), bars=s["length"] / s["bar"], ins_notes=len(notes),
                          vocal_notes=sum(n[2] is not None for n in s["voices"].get("Vocal", [])),
                          chords=len(s["chords"]), sections=s["sections"], bad_bars=s["bad_bars"])))
