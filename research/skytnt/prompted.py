"""Continue a J-pop chord-progression intro (piano, bass, drums, empty lead) with SkyTNT midi-model."""
import sys, types, time, argparse
import numpy as np
CODE = __import__("os").environ.get("SKYTNT_CODE", "skytnt-code")
sys.path.insert(0, CODE)
for m in ["gradio", "requests", "midi_synthesizer"]:
    mod = types.ModuleType(m); mod.MidiSynthesizer = object; mod.Info = mod.Error = print
    sys.modules[m] = mod
import onnxruntime as rt
import app_onnx as A
import MIDI
A.device = "cpu"

NOTE = {"C":0,"C#":1,"Db":1,"D":2,"Eb":3,"E":4,"F":5,"F#":6,"G":7,"Ab":8,"A":9,"Bb":10,"B":11}
QUAL = {"":[0,4,7],"m":[0,3,7],"M7":[0,4,7,11],"m7":[0,3,7,10],"7":[0,4,7,10],"sus4":[0,5,7],"add9":[0,4,7,14]}
PROGS = {
 "oudou": "FM7 G7 Em7 Am7 FM7 G7 Am Am",                 # 王道進行 IV-V-iii-vi
 "komuro": "Am F G C Am F G G",                          # 小室進行 vi-IV-V-I
 "canon": "C G Am Em F C F G",                           # カノン進行
 "marunouchi": "FM7 E7 Am7 Gm7:C7 FM7 E7 Am7 Am7",       # 丸の内進行
}
def chord(sym):
    root = sym[:2] if len(sym) > 1 and sym[1] in "#b" else sym[:1]
    return NOTE[root], QUAL[sym[len(root):]]

def intro(prog, bpm, tpq=480):
    pno, bass, drm = [], [], []
    bar = 4 * tpq; e = tpq // 2
    t0 = 0
    for b, sym in enumerate(PROGS[prog].split()):
        parts = sym.split(":"); span = bar // len(parts)
        for k, s in enumerate(parts):
            r, q = chord(s); st = t0 + k * span
            voicing = [60 + ((r + i) % 12) if (r + i) % 12 >= 4 else 72 + (r + i) % 12 - 12 + 12 for i in q]
            voicing = sorted(55 + ((r + i - 55) % 12) for i in q)
            for on, du in ([(0, e*3), (e*3, e*3), (e*6, e*2)] if span == bar else [(0, e*3), (e*3, e)]):
                if on < span:
                    for p in voicing: pno.append(["note", st+on, du-20, 0, p, 72])
            for j in range(span // e):
                bass.append(["note", st + j*e, e-30, 1, 36 + r, 90 if j % 2 == 0 else 70])
        for j in range(8):
            drm.append(["note", t0 + j*e, e, 9, 42, 70])
            if j in (0, 5): drm.append(["note", t0 + j*e, e, 9, 36, 100])
            if j in (2, 6): drm.append(["note", t0 + j*e, e, 9, 38, 95])
        t0 += bar
    hdr = [["set_tempo", 0, int(6e7 / bpm)], ["time_signature", 0, 4, 2, 24, 8], ["key_signature", 0, 0, 0]]
    lead = [["patch_change", 0, 3, A.patch2number[LEAD]]]
    return [tpq, hdr + [["patch_change", 0, 0, 0]] + pno, [["patch_change", 0, 1, 33]] + bass,
            [["patch_change", 0, 2, 48]], lead, [["patch_change", 0, 9, 0]] + drm]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--prog", required=True)
ap.add_argument("--bpm", type=int, default=128); ap.add_argument("--events", type=int, default=1000)
ap.add_argument("--batch", type=int, default=2); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--lead", default="Flute"); ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--out", required=True)
a = ap.parse_args(); LEAD = a.lead
so = rt.SessionOptions(); so.intra_op_num_threads = 4
base = rt.InferenceSession(f"{a.model}/onnx/model_base.onnx", so, providers=["CPUExecutionProvider"])
tm = rt.InferenceSession(f"{a.model}/onnx/model_token.onnx", so, providers=["CPUExecutionProvider"])
tok = A.get_tokenizer(f"{a.model}/config.json")
score = intro(a.prog, a.bpm)
open(f"{a.out}_prompt.mid", "wb").write(MIDI.score2midi(score))
seq = tok.tokenize(score, remove_empty_channels=False)
seq = [s for s in seq if s[0] != tok.eos_id]
prompt = np.asarray([seq] * a.batch, dtype=np.int64)
seqs = [list(prompt[b]) for b in range(a.batch)]
gen = np.random.RandomState(a.seed); t = time.time()
for ts in A.generate((base, tm, tok), prompt, batch_size=a.batch, max_len=prompt.shape[1] + a.events, temp=a.temp,
                     top_p=0.94, top_k=20, disable_patch_change=True,
                     disable_channels=[c for c in range(16) if c not in (0, 1, 2, 3, 9)], generator=gen):
    for b in range(a.batch): seqs[b].append(ts[b])
print("seconds", round(time.time() - t, 1), "prompt", len(seq), file=sys.stderr)
for b in range(a.batch):
    open(f"{a.out}_{b}.mid", "wb").write(MIDI.score2midi(tok.detokenize(np.asarray(seqs[b]).tolist())))
