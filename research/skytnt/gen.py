import sys, types, time, json, argparse
import numpy as np
CODE = __import__("os").environ.get("SKYTNT_CODE", "skytnt-code")
W = sys.argv.pop(sys.argv.index("--model")+1); sys.argv.remove("--model")
sys.path.insert(0, CODE)
for m in ["gradio", "requests", "midi_synthesizer"]:
    mod = types.ModuleType(m); mod.MidiSynthesizer = object; mod.Info = mod.Error = print
    sys.modules[m] = mod
import onnxruntime as rt
import app_onnx as A
import MIDI
A.device = "cpu"
ap = argparse.ArgumentParser()
ap.add_argument("--events", type=int, default=600)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--bpm", type=int, default=120)
ap.add_argument("--key", type=int, default=0, help="sharps/flats -7..7")
ap.add_argument("--minor", type=int, default=0)
ap.add_argument("--instr", default="Acoustic Grand,Electric Bass(finger),String Ensemble 1,Flute")
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
so = rt.SessionOptions(); so.intra_op_num_threads = 4
base = rt.InferenceSession(f"{W}/onnx/model_base.onnx", so, providers=["CPUExecutionProvider"])
tok_m = rt.InferenceSession(f"{W}/onnx/model_token.onnx", so, providers=["CPUExecutionProvider"])
tok = A.get_tokenizer(f"{W}/config.json")
mid = [[tok.bos_id] + [tok.pad_id] * (tok.max_token_seq - 1)]
mid.append(tok.event2tokens(["time_signature", 0, 0, 0, 3, 1]))
mid.append(tok.event2tokens(["key_signature", 0, 0, 0, a.key + 7, a.minor]))
mid.append(tok.event2tokens(["set_tempo", 0, 0, 0, a.bpm]))
patches = {}
c = 0
for name in a.instr.split(","):
    patches[c] = A.patch2number[name]; c = c + 1 if c != 8 else 10
patches[9] = 0
if tok.version != "v2": mid = [mid[0]] + mid[3:]
for i, (ch, p) in enumerate(patches.items()):
    mid.append(tok.event2tokens(["patch_change", 0, 0, i + 1, ch, p]))
prompt = np.asarray([mid] * a.batch, dtype=np.int64)
dis = [i for i in range(16) if i not in patches]
gen = np.random.RandomState(a.seed)
t = time.time()
seqs = [list(prompt[b]) for b in range(a.batch)]
for tok_seq in A.generate((base, tok_m, tok), prompt, batch_size=a.batch, max_len=prompt.shape[1] + a.events,
                          temp=a.temp, top_p=0.94, top_k=20, disable_patch_change=True,
                          disable_channels=dis, generator=gen):
    for b in range(a.batch):
        seqs[b].append(tok_seq[b])
print("seconds", round(time.time() - t, 1), file=sys.stderr)
for b in range(a.batch):
    s = np.asarray(seqs[b]).tolist()
    score = tok.detokenize(s)
    open(f"{a.out}_{b}.mid", "wb").write(MIDI.score2midi(score))
