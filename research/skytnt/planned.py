"""SkyTNT midi-model, decoded under a song plan: each bar has a chord and key; pitches are masked to fit."""
import sys, types, time, argparse, json
import numpy as np
sys.path.insert(0, __import__("os").environ.get("SKYTNT_CODE", "skytnt-code"))
for m in ["gradio", "requests", "midi_synthesizer"]:
    mod = types.ModuleType(m); mod.MidiSynthesizer = object; mod.Info = mod.Error = print
    sys.modules[m] = mod
import onnxruntime as rt
import app_onnx as A
import MIDI
A.device = "cpu"
from prompted_lib import chord, NOTE

MAJOR = [0, 2, 4, 5, 7, 9, 11]
LOOSE = __import__("os").environ.get("LOOSE") == "1"  # fewer rules; pick the best of many candidates instead
PLANS = {
 "full60": [  # (section, key root, chords one per bar; "X:Y" = two per bar)
  ("intro", 0, "FM7 G7 Em7 Am7"),
  ("A", 0, "C G Am Em F C Dm7 G"),
  ("A", 0, "C G Am Em F C Dm7:G7 C"),
  ("B", 0, "F G Em Am Dm7 Em7 F G7"),
  ("chorus", 0, "FM7 G7 Em7 Am7 FM7 G7 Am7 C7"),
  ("chorus", 0, "FM7 G7 Em7 Am Dm7 G7 C A7"),
  ("chorus", 2, "GM7 A7 F#m7 Bm7 GM7 A7 Bm7 D7"),
  ("chorus", 2, "GM7 A7 F#m7 Bm Em7 A7 D D"),
 ],
 "game32": [  # the game's 32-bar chart length
  ("intro", 0, "FM7 G7 Em7 Am7"),
  ("A", 0, "C G Am Em F C Dm7 G"),
  ("B", 0, "Dm7 Em7 F G7"),
  ("chorus", 0, "FM7 G7 Em7 Am FM7 G7 C A7"),
  ("chorus", 2, "GM7 A7 F#m7 Bm GM7 A7 D D"),
 ],
}
_os = __import__("os")
SONG = json.load(open(_os.environ["PLANFILE"])) if _os.environ.get("PLANFILE") else None
PLAN = [tuple(x) for x in SONG["sections"]] if SONG else PLANS[_os.environ.get("PLAN", "full60")]
BARS = []
for sec, key, s in PLAN:
    for sym in s.split():
        BARS.append((sec, key, [chord(x) for x in sym.split(":")]))

def allowed(bar, pos16, ch):
    """pitch classes allowed at this bar/position for this channel"""
    sec, key, chs = BARS[bar]
    r, q = chs[min(len(chs) - 1, (pos16 % 64) * len(chs) // 64)]
    tones = {(r + i) % 12 for i in q}
    scale = {(key + i) % 12 for i in MAJOR}
    if ch == 1:
        return tones, (28, 55)
    if ch == 3:
        avoid = {(t + 1) % 12 for t in tones}
        if LOOSE:
            # chord tones only on beats 1 and 3; elsewhere any scale tone, but no half step over a chord tone on a beat
            if pos16 in (0, 32):
                return tones, (62, 86)
            return (tones | (scale - avoid) if pos16 % 16 == 0 else tones | scale), (62, 86)
        # chord tones on every beat; off the beat, scale tones that are not a half step above a chord tone
        return (tones if pos16 % 16 == 0 else tones | (scale - avoid)), (64, 86)
    return tones, (48, 79)

def chord_room(bar, pos16):
    """sixteenths left until the bar's chord changes"""
    n = len(BARS[bar][2]); span = 64 // n
    return (pos16 // span + 1) * span - pos16

def root_fifth(bar, pos16):
    chs = BARS[bar][2]; r, q = chs[min(len(chs) - 1, pos16 * len(chs) // 64)]
    return {r % 12, (r + 7) % 12}

HOOK_RHYTHMS = [  # (onset, length) in eighths within a bar
    [(0, 2), (2, 1), (3, 3), (6, 2)],
    [(0, 3), (3, 3), (6, 2)],
    [(1, 1), (2, 2), (4, 1), (5, 3)],
    [(0, 1), (1, 1), (2, 2), (4, 2), (6, 2)],
    [(0, 4), (5, 1), (6, 2)],
]

def song_hook(seed):
    """4-bar intro hook: a two-bar rhythm repeated, chord tones moving by small steps."""
    rng = np.random.RandomState(seed)
    r1, r2 = rng.choice(len(HOOK_RHYTHMS), 2, replace=False)
    out, prev = [], 72 + rng.randint(0, 6)
    for b in range(4):
        _, _, chs = BARS[b]; r, q = chs[0]
        pcs = {(r + i) % 12 for i in q}
        cands = [p for p in range(67, 85) if p % 12 in pcs]
        for k, (on, du) in enumerate(HOOK_RHYTHMS[r1 if b % 2 == 0 else r2]):
            last = b == 3 and k == len(HOOK_RHYTHMS[r2]) - 1
            near = sorted(cands, key=lambda p: (abs(p - prev), rng.rand()))
            p = near[0] if last else near[rng.randint(0, min(3, len(near)))]
            if p == prev and len(near) > 1 and not last: p = near[1]
            out.append((b * 8 + on, du, p)); prev = p
    return out

def intro_score(tpq=480, bpm=128, lead=80):
    pno, bass, drm, mel = [], [], [], []
    e = tpq // 2; bar = 4 * tpq
    for b in range(4):
        _, _, chs = BARS[b]; r, q = chs[0]; t0 = b * bar
        for p in sorted(55 + ((r + i - 55) % 12) for i in q):
            for on, du in [(0, 3*e), (3*e, 3*e), (6*e, 2*e)]:
                pno.append(["note", t0 + on, du - 20, 0, p, 72])
        for j in range(8):
            bass.append(["note", t0 + j*e, e - 30, 1, 36 + r, 90 if j % 2 == 0 else 70])
            drm.append(["note", t0 + j*e, e, 9, 42, 70])
            if j in (0, 3, 5): drm.append(["note", t0 + j*e, e, 9, 36, 100])
            if j in (2, 6): drm.append(["note", t0 + j*e, e, 9, 38, 95])
    # a short hook over the intro, so the lead channel is clearly melodic
    hook = [(0, 2, 76), (2, 1, 77), (3, 3, 79), (6, 2, 76),            # FM7
            (8, 2, 74), (10, 1, 76), (11, 3, 77), (14, 2, 74),         # G7
            (16, 2, 71), (18, 1, 74), (19, 3, 76), (22, 2, 79),        # Em7
            (24, 3, 81), (27, 1, 79), (28, 4, 76)]                     # Am7
    if SONG:
        hook = song_hook(SONG.get("hook_seed", 0))
    for on, du, p in hook:
        mel.append(["note", on * e, du * e - 30, 3, p, 96])
    drm.append(["note", 0, e, 9, 49, 110])
    hdr = [["set_tempo", 0, int(6e7 / bpm)], ["time_signature", 0, 4, 2, 24, 8], ["key_signature", 0, SONG.get("sf", 0) if SONG else 0, SONG.get("minor", 0) if SONG else 0]]
    return [tpq, hdr + [["patch_change", 0, 0, 0]] + pno, [["patch_change", 0, 1, 33]] + bass,
            [["patch_change", 0, 2, 48]], [["patch_change", 0, 3, lead]] + mel, [["patch_change", 0, 9, 0]] + drm]

def run(model, tok, prompt, batch, gen, temp=1.0, top_p=0.94, top_k=20, max_events=int(__import__("os").environ.get("MAXEV", 2400))):
    P = tok.parameter_ids; mts = tok.max_token_seq
    input_tensor = prompt.copy(); cur_len = input_tensor.shape[1]
    # absolute beat count reached by the prompt
    t1 = 0
    for tokens in prompt[0]:
        if tokens[0] in tok.id_events:
            ev = tok.tokens2event(list(tokens))
            if ev: t1 += ev[1]
    lead_track = None
    for tokens in prompt[0]:
        if tokens[0] in tok.id_events:
            ev = tok.tokens2event(list(tokens))
            if ev and ev[0] == "note" and ev[4] == 3: lead_track = ev[3]
    print("lead track", lead_track, file=sys.stderr)
    T1 = [t1] * batch; LAST = [t1] * batch; LP = [None] * batch; RC = [0] * batch; GAP = int(__import__('os').environ.get('GAP', 0)); end = [False] * batch; total_beats = 4 * len(BARS)
    m0i, m0o, past_len = {}, {}, 0
    emb = 1024; count = 0
    while not all(end) and count < max_events:
        m0i["x"] = rt.OrtValue.ortvalue_from_numpy(input_tensor[:, past_len:], device_type="cpu")
        m0o["hidden"] = rt.OrtValue.ortvalue_from_shape_and_type((batch, cur_len - past_len, emb), element_type=np.float32, device_type="cpu")
        io = A.apply_io_binding(model[0], m0i, m0o, batch, past_len, cur_len); model[0].run_with_iobinding(io)
        hidden = m0o["hidden"].numpy()[:, -1:]
        seq = np.zeros((batch, 0), dtype=np.int64); names = [""] * batch; vals = [dict() for _ in range(batch)]
        m1i = {"hidden": rt.OrtValue.ortvalue_from_numpy(hidden, device_type="cpu")}; m1o = {}
        for i in range(mts):
            mask = np.zeros((batch, tok.vocab_size), dtype=np.int64)
            for b in range(batch):
                if end[b]:
                    mask[b, tok.pad_id] = 1; continue
                if i == 0:
                    mask[b, [tok.event_ids["note"], tok.event_ids["control_change"], tok.eos_id]] = 1
                    continue
                pn = tok.events[names[b]]
                if i > len(pn):
                    mask[b, tok.pad_id] = 1; continue
                name = pn[i - 1]; ids = P[name]
                if name == "channel":
                    ids = [ids[c] for c in (0, 1, 2, 3, 9)]
                elif name == "pitch" and vals[b]["channel"] != 9:
                    beat = T1[b] + vals[b]["time1"]; pos16 = (beat % 4) * 16 + vals[b]["time2"]
                    bar = min(beat // 4, len(BARS) - 1)
                    ch = vals[b]["channel"]
                    pcs, (lo, hi) = allowed(bar, pos16, ch)
                    ok = [p for p in range(lo, hi + 1) if p % 12 in pcs]
                    if ch in (0, 2):  # keep the low register open: only root and fifth below G3
                        rf = root_fifth(bar, pos16); ok = [p for p in ok if p >= 55 or p % 12 in rf]
                    if ch == 3 and LP[b] is not None:
                        near = [p for p in ok if abs(p - LP[b]) <= (9 if LOOSE else 7) and not (RC[b] >= (3 if LOOSE else 2) and p == LP[b])]
                        ok = near or ok
                    ids = [ids[p] for p in ok]
                elif name == "duration" and vals[b]["channel"] != 9:
                    beat = T1[b] + vals[b]["time1"]; pos16 = (beat % 4) * 16 + vals[b]["time2"]
                    bar = min(beat // 4, len(BARS) - 1)
                    ids = ids[1:max(1, chord_room(bar, pos16)) + 1]
                elif name == "time1":
                    ids = ids[:5]
                mask[b, ids] = 1
            mask = mask[:, None, :]
            x = seq
            if i != 0:
                if i == 1:
                    m1i["hidden"] = rt.OrtValue.ortvalue_from_numpy(np.zeros((batch, 0, emb), dtype=np.float32), device_type="cpu")
                x = x[:, -1:]
            m1i["x"] = rt.OrtValue.ortvalue_from_numpy(x, device_type="cpu")
            m1o["y"] = rt.OrtValue.ortvalue_from_shape_and_type((batch, 1, tok.vocab_size), element_type=np.float32, device_type="cpu")
            io = A.apply_io_binding(model[1], m1i, m1o, batch, i, i + 1); model[1].run_with_iobinding(io)
            logits = m1o["y"].numpy()
            sc = A.softmax(logits / temp, -1) * mask
            for b in range(batch):
                if not end[b] and i > 0 and i <= len(tok.events[names[b]]) and tok.events[names[b]][i - 1] == "track" and names[b] == "note":
                    nb = T1[b] + vals[b].get("time1", 0)
                    breath = (nb // 4) % 2 == 1 and nb % 4 >= 2  # leave the end of every 2-bar phrase free
                    if GAP and nb - LAST[b] >= GAP and not breath:
                        keep = sc[b, 0, P["track"][lead_track]]
                        sc[b] = 0; sc[b, 0, P["track"][lead_track]] = max(keep, 1e-6)
            s = A.sample_top_p_k(sc, top_p, top_k, gen)
            for b in range(batch):
                if end[b]: continue
                if i == 0:
                    if s[b].item() == tok.eos_id: end[b] = True
                    else: names[b] = tok.id_events[s[b].item()]
                else:
                    pn = tok.events[names[b]]
                    if i <= len(pn):
                        vals[b][pn[i - 1]] = P[pn[i - 1]].index(s[b].item())
            seq = s if i == 0 else np.concatenate([seq, s], axis=1)
            if all(end[b] or len(tok.events[names[b]]) == i for b in range(batch)):
                break
        for b in range(batch):
            if not end[b]:
                T1[b] += vals[b].get("time1", 0)
                if names[b] == "note" and vals[b].get("channel") == 3:
                    LAST[b] = T1[b]; p = vals[b]["pitch"]
                    RC[b] = RC[b] + 1 if p == LP[b] else 1; LP[b] = p
                if T1[b] >= total_beats: end[b] = True
        if seq.shape[1] < mts:
            seq = np.pad(seq, ((0, 0), (0, mts - seq.shape[1])), constant_values=tok.pad_id)
        input_tensor = np.concatenate([input_tensor, seq[:, None, :]], axis=1)
        past_len = cur_len; cur_len += 1; count += 1
        if count % 200 == 0: print("events", count, "beats", T1, file=sys.stderr, flush=True)
    return input_tensor

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--bpm", type=int, default=128)
ap.add_argument("--batch", type=int, default=2); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--lead", type=int, default=80); ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
so = rt.SessionOptions(); so.intra_op_num_threads = 4
model = [rt.InferenceSession(f"{a.model}/onnx/model_base.onnx", so, providers=["CPUExecutionProvider"]),
         rt.InferenceSession(f"{a.model}/onnx/model_token.onnx", so, providers=["CPUExecutionProvider"])]
tok = A.get_tokenizer(f"{a.model}/config.json")
if SONG:
    a.bpm, a.lead = SONG["bpm"], SONG["lead"]
score = intro_score(bpm=a.bpm, lead=a.lead)
seq = [s for s in tok.tokenize(score, remove_empty_channels=False) if s[0] != tok.eos_id]
prompt = np.asarray([seq] * a.batch, dtype=np.int64)
t = time.time()
out = run(model, tok, prompt, a.batch, np.random.RandomState(a.seed), temp=a.temp)
print("seconds", round(time.time() - t, 1), file=sys.stderr)
limit = 4 * len(BARS) * 480
for b in range(a.batch):
    sc = tok.detokenize(out[b].tolist())
    sc = [sc[0]] + [[e for e in tr if e[1] < limit] for tr in sc[1:]]
    open(f"{a.out}_{b}.mid", "wb").write(MIDI.score2midi(sc))
