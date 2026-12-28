#!/usr/bin/env python3
"""Trial 6: controlled comparison with the exact Trial 5 trained pitch model.
Regular hypermeter, whole-phrase rhythm, no retraining or production changes.
"""
import argparse, collections, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
import mido
from phrase_lm import extract, split, signature, PhraseLM, sample, phrase_stats, bar_ticks, density
from meter_lm import METERS, diagnostics, render
from composer_ai import ROOT

def plan_regular(works, mid, phrase_bars, seed):
    bt=bar_ticks(mid)
    pool=[p for _,m,_,ps in works if m==mid for p in ps
          if p["phase"]==0 and len(p["o"])==phrase_bars*bt]
    if not pool:raise ValueError("no complete regular phrases in training corpus")
    rng=random.Random(seed); result=[]; last=None
    for j in range(8//phrase_bars):
        # Select entire annotated phrase rhythm, not unrelated individual bars.
        # Keep the density context close, but leave local detail learned from the score.
        choices=pool
        if last is not None:
            near=[p for p in pool if abs(density(p["o"])-last)<=1]
            if near:choices=near
        p=rng.choice(choices); o=p["o"].copy()
        last=density(o)
        result.append(dict(phase=0,o=o,density=last))
    return result

def validate_plan(plan,mid,phrase_bars):
    bt=bar_ticks(mid)
    assert all(p["phase"]==0 and len(p["o"])==phrase_bars*bt for p in plan)
    assert sum(len(p["o"]) for p in plan)==8*bt

def mark_midi(path,mid,phrase_bars):
    mf=mido.MidiFile(str(path))
    # quarter-note ticks per bar; both compound and simple meter covered.
    bar=mf.ticks_per_beat*bar_ticks(mid)//4
    tr=mido.MidiTrack()
    for j in range(8//phrase_bars):
        tr.append(mido.MetaMessage("marker",text=f"Phrase {j+1}",time=0 if j==0 else phrase_bars*bar))
    tr.append(mido.MetaMessage("marker",text="End of bar 8",time=phrase_bars*bar))
    tr.append(mido.MetaMessage("end_of_track",time=0))
    mf.tracks.append(tr)
    mf.save(str(path))
    sig=[]; tempos=[]
    for track in mf.tracks:
        t=0
        for msg in track:
            t+=msg.time
            if msg.type=="time_signature":sig.append((t,msg.numerator,msg.denominator))
            if msg.type=="set_tempo":tempos.append((t,msg.tempo))
    num,den=map(int,METERS[mid].split("/"))
    assert sig==[(0,num,den)]
    assert len(tempos)==1 and tempos[0][0]==0
    return dict(time_signatures=sig,tempo_bpm=mido.tempo2bpm(tempos[0][1]),bars=8)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("regular-phrase-audition"))
    p.add_argument("--seed",type=int,default=20261216)
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(a.seed)
    # This is our own exact previous experiment artifact; it contains numpy
    # scalars in the vocabulary so weights_only=False is required for that file.
    checkpoint=torch.load(a.previous/"model.pt",map_location="cpu",weights_only=False)
    original=json.loads((a.previous/"training.json").read_text(encoding="utf-8"))
    data,failed=extract();tr,va=split(data)
    if [w[0] for w in tr]!=original["train_works"] or [w[0] for w in va]!=original["validation_works"]:
        raise ValueError("corpus split differs from trial 5")
    states=sorted({tuple(z) for _,_,_,ps in tr for p in ps for z in p["x"]})
    if states!=checkpoint["states"]:raise ValueError("vocabulary differs from checkpoint")
    model=PhraseLM(states);model.load_state_dict(checkpoint["state"]);model.eval()
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    signatures={signature(p["x"]) for _,_,_,ps in data for p in ps}
    tracks=[];reject=[];support={}
    for mid in (0,1):
        counts=collections.Counter(len(p["o"])//bar_ticks(mid) for _,m,_,ps in tr if m==mid for p in ps
                                   if p["phase"]==0 and len(p["o"])%bar_ticks(mid)==0)
        support[METERS[mid]]=dict(counts)
        print("REGULAR PHRASE SUPPORT",METERS[mid],dict(counts),flush=True)
        for j in range(3):
            pref=4 if j<2 else 2
            length=next((v for v in (pref,6-pref) if counts[v]>=3),None)
            if length is None:continue
            for attempt in range(8):
                seed=a.seed+mid*1000+j*10+attempt
                try:
                    plan=plan_regular(tr,mid,length,seed);validate_plan(plan,mid,length)
                    x,o=sample(model,plan,mid,j%2,seed)
                    d=diagnostics(x,o,mid)
                    if d["soprano_notes"]<8 or d["distinct_sonorities"]<5:raise ValueError("static output")
                    for off in range(0,len(x),length*bar_ticks(mid)):
                        if signature(x[off:off+length*bar_ticks(mid)]) in signatures:raise ValueError("exact source melody phrase")
                    ident=hashlib.sha256(f"regular:{mid}:{seed}".encode()).hexdigest()[:16]
                    row=render(x,o,mid,ident,a.out)
                    info=mark_midi(a.out/row["midi"],mid,length)
                    row.update(model="PhraseLM-v1/regular-whole-phrase",seed=seed,mode=j%2,phrases=phrase_stats(x,o,plan,mid),meter_check=info)
                    tracks.append(row);print("VALID",row,flush=True);break
                except (ValueError,RuntimeError) as e:
                    reject.append(dict(meter=METERS[mid],seed=seed,reason=str(e)))
                    print("REJECT",METERS[mid],seed,str(e),flush=True)
    if not tracks:raise ValueError("no regular candidates")
    random.Random(a.seed).shuffle(tracks)
    payload=dict(version=1,batch="regular-"+str(a.seed),tracks=tracks,rejected=reject,
                 support=support,checkpoint_source="Trial 5 run 49732578998 artifact 16968353417")
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8")
    html=html.replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    html=html.replace('["groove","グルーヴ感"]','["meter","途中で拍子が崩れないか"]').replace('["genre","ジャンルらしさ"]','["phrase","小節・フレーズのまとまり"]').replace('["arrangement","伴奏・編曲"]','["density","音価・音符密度の自然さ"]')
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("Valid candidates:",len(tracks),"rejected:",len(reject),flush=True)
if __name__=="__main__":main()
