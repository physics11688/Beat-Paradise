#!/usr/bin/env python3
"""Trial 3: learn joint voice leading from human-composed Bach chorales.
This is a classical diagnostic, not a general-genre composer.
"""
import argparse, collections, hashlib, json, math, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from music21 import corpus, note, meter
from composer_ai import ROOT
from preview_composer import render
from render_audio import midi

T=64 # eight 4/4 bars, eighth-note resolution
ROLES=4 # bass, tenor, alto, soprano
BOS=0

def extract():
    data=[]; failures=[]
    for name in corpus.chorales.Iterator(returnType="filename"):
        try:
            score=corpus.parse(name)
            if len(score.parts)!=4: continue
            parts=list(score.parts)
            # Only unambiguous SATB monophonic parts in fixed meter.
            sigs={s.ratioString for s in score.recurse().getElementsByClass(meter.TimeSignature)}
            if not sigs or not sigs <= {"4/4","2/2"}: continue
            key=score.analyze("key")
            if key.mode not in ("major","minor"):continue
            shift=-(key.tonic.pitchClass if key.tonic.pitchClass<=6 else key.tonic.pitchClass-12)
            measures=list(parts[0].getElementsByClass("Measure"))
            starts=[float(m.offset) for m in measures if abs(float(m.duration.quarterLength)-4)<1e-6]
            end=float(score.highestTime)
            grid=np.full((round(end*2),4),-1,dtype=np.int16)
            for r,part in enumerate(reversed(parts)):
                for n in part.flatten().notes:
                    if not isinstance(n,note.Note):raise ValueError("polyphonic voice")
                    a=round(float(n.offset)*2);b=round(float(n.offset+n.duration.quarterLength)*2)
                    if b<=a or a<0 or b>len(grid):continue
                    if (grid[a:b,r]>=0).any():raise ValueError("overlap")
                    grid[a:b,r]=int(n.pitch.midi)+shift
            windows=[]
            for start in starts:
                a=round(start*2)
                if any(not any(abs(start+4*j-s)<1e-6 for s in starts) for j in range(8)):continue
                x=grid[a:a+T]
                if x.shape==(T,4) and np.all(x>=0) and np.all(x<=127):windows.append(x)
            if windows:data.append((str(name),int(key.mode=="minor"),windows))
        except Exception as e:failures.append([str(name),str(e)])
    return data,failures

def signature(x):
    # Invariant to transposition. Exact tune fragments grouped before splitting.
    a=x[:,3].astype(int)
    return tuple(np.diff(a))

def split(data):
    # Union any works sharing a complete transposition-invariant soprano window.
    parent=list(range(len(data)))
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for i,(_,_,xs) in enumerate(data):
        for x in xs:
            s=signature(x)
            if s in seen:parent[root(i)]=root(seen[s])
            else:seen[s]=i
    groups=collections.defaultdict(list)
    for i,v in enumerate(data):groups[root(i)].append(v)
    ordered=sorted(groups.values(),key=lambda g:hashlib.sha256(g[0][0].encode()).hexdigest())
    train=[];val=[]
    for i,g in enumerate(ordered):(val if i%6==0 else train).extend(g)
    return train,val

class JointLM(nn.Module):
    def __init__(self,states,width=96):
        super().__init__()
        self.register_buffer("states",torch.tensor([(0,0,0,0)]+states,dtype=torch.long))
        self.pitch=nn.Embedding(128,24)
        self.proj=nn.Linear(96,width)
        self.state=nn.Embedding(len(states)+1,width)
        self.pos=nn.Embedding(T,width)
        self.mode=nn.Embedding(2,width)
        self.gru=nn.GRU(width,width,2,batch_first=True,dropout=.1)
        self.head=nn.Linear(width,len(states)+1)
        self.motion=nn.Linear(width,4*25)
    def forward(self,x,mode,h=None,offset=0):
        p=self.states[x]
        pos=torch.arange(offset,offset+x.shape[1],device=x.device)
        z=self.state(x)+self.proj(self.pitch(p).flatten(-2))+self.pos(pos)+self.mode(mode)[:,None]
        out,h=self.gru(z,h)
        return self.head(out),self.motion(out).reshape(*out.shape[:2],4,25),h

def sequences(data,lookup):
    return [(torch.tensor([lookup.get(tuple(row),-100) for row in x]),m) for _,m,xs in data for x in xs]

def train_epoch(model,data,optimizer=None):
    train=optimizer is not None;model.train(train)
    ids=torch.randperm(len(data)) if train else torch.arange(len(data))
    total=0.;count=0
    for batch in ids.split(32):
        y=torch.stack([data[i][0] for i in batch]);m=torch.tensor([data[i][1] for i in batch])
        x=torch.cat([torch.zeros_like(y[:,:1]),y[:,:-1]],1).clamp_min(0)
        with torch.set_grad_enabled(train):
            logits,move,_=model(x,m)
            nll=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100,reduction="sum")
            valid=(y>=0)&(x>0)
            target=(model.states[y.clamp_min(0)]-model.states[x]).clamp(-12,12)+12
            ml=F.cross_entropy(move[valid].reshape(-1,25),target[valid].reshape(-1),reduction="mean") if valid.any() else nll*0
            n=(y>=0).sum().item()
            if train:
                optimizer.zero_grad();(nll/max(n,1)+.3*ml).backward()
                nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        total+=float(nll.detach());count+=n
    return total/max(count,1)

def stats(x):
    dx=np.abs(np.diff(x,axis=0))
    changes=dx>0
    return dict(mean_movement=[float(dx[:,r][changes[:,r]].mean()) if changes[:,r].any() else 0. for r in range(4)],
                leaps_over_octave=[int((dx[:,r]>12).sum()) for r in range(4)],
                soprano_leaps_over_fifth=int((dx[:,3]>7).sum()),
                distinct_sonorities=len(set(map(tuple,x.tolist()))),
                voice_crossings=int((x[:,:-1]>x[:,1:]).sum()))

@torch.inference_mode()
def sample(model,mode,seed,weight):
    model.eval();rng=torch.Generator().manual_seed(seed)
    prev=torch.zeros((1,1),dtype=torch.long);h=None;out=[]
    for t in range(T):
        z,m,h=model(prev,torch.tensor([mode]),h,t)
        z=z[0,0].clone();z[0]=-torch.inf
        if t:
            delta=model.states-model.states[prev.item()]
            # Auxiliary learned distribution of per-voice movement.
            # Cap extreme leaps as a deliberately conservative chorale experiment,
            # not a universal musical rule; allow nonchord tones found in the data.
            if weight:
                ix=delta.clamp(-12,12)+12
                movement=m[0,0].log_softmax(-1)
                z+=weight*sum(movement[r,ix[:,r]] for r in range(4))
                z[(delta.abs()>12).any(-1)]=-torch.inf
        if not torch.isfinite(z).any():raise ValueError("no valid transition")
        v,idx=z.topk(min(12,len(z)))
        token=idx[torch.multinomial((v/.85).softmax(0),1,generator=rng)].item()
        prev=torch.tensor([[token]])
        out.append(model.states[token].numpy().copy())
    return np.array(out)

def event_rows(x):
    events=[]
    for r,ch in enumerate((0,1,2,3)):
        a=0
        while a<len(x):
            b=a+1
            while b<len(x) and x[b,r]==x[a,r]:b+=1
            events.append([ch,a/2,int(x[a,r]),(b-a)/2*.98,[76,63,66,82][r]])
            a=b
    return sorted(events,key=lambda e:(e[1],e[0],e[2]))

def render_score(x,ident,out):
    # Existing MIDI renderer only supports 3 melodic programs; write 4-voice MIDI
    # through pretty_midi and apply identical rendering to all comparison clips.
    import pretty_midi, subprocess, os
    from render_audio import inspect, SF
    pm=pretty_midi.PrettyMIDI(initial_tempo=96)
    instruments=[pretty_midi.Instrument(19) for _ in range(4)]
    for ch,t,n,d,v in event_rows(x):
        instruments[ch].notes.append(pretty_midi.Note(v,n,t*60/96,(t+d)*60/96))
    pm.instruments=instruments
    mid=out/"midi"/(ident+".mid");wav=out/(ident+".wav");mp3=out/"audio"/(ident+".mp3")
    pm.write(str(mid))
    subprocess.run(["fluidsynth","-ni","-R","0","-C","0","-g","0.6","-r","44100","-F",str(wav),str(SF),str(mid)],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(wav),"-af","loudnorm=I=-18:TP=-1.5:LRA=11","-t","20.35","-c:a","libmp3lame","-b:a","160k",str(mp3)],check=True)
    wav.unlink()
    peak,rms,duration=inspect(mp3)
    if not .002<peak<.95 or not 19.8<=duration<=21:raise ValueError("render validation")
    return dict(id=ident,genre="classical / chorale",audio="audio/"+mp3.name,midi="midi/"+mid.name,metrics=stats(x),peak=peak,rms=rms,duration=duration)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("chorale-audition"))
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--seed",type=int,default=20261216)
    a=p.parse_args();torch.manual_seed(a.seed);torch.set_num_threads(4);random.seed(a.seed)
    data,fail=extract();train,val=split(data)
    if len(train)<50 or len(val)<5:raise RuntimeError(f"insufficient corpus {len(train)}/{len(val)}")
    states=sorted({tuple(row) for _,_,xs in train for x in xs for row in x})
    lookup={s:i+1 for i,s in enumerate(states)}
    tr=sequences(train,lookup);va=sequences(val,lookup)
    print("Corpus works",len(train),len(val),"windows",len(tr),len(va),"states",len(states),flush=True)
    model=JointLM(states);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    hist=[];best=float("inf");best_state=None
    for i in range(a.epochs):
        nll=train_epoch(model,tr,opt);v=train_epoch(model,va)
        hist.append([i+1,nll,v]);print("epoch",i+1,nll,v,flush=True)
        if v<best:best=v;best_state={k:t.detach().clone() for k,t in model.state_dict().items()}
    model.load_state_dict(best_state)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    torch.save(dict(state=model.state_dict(),states=states),a.out/"model.pt")
    report=dict(train_works=[x[0] for x in train],validation_works=[x[0] for x in val],
                train_windows=len(tr),validation_windows=len(va),unknown_validation=float(torch.stack([x[0] for x in va]).lt(0).float().mean()),
                history=hist,failures=fail,source="music21 Bach chorales; tonic normalized; public-domain compositions; no modern editions or audio distributed")
    (a.out/"training.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    tracks=[]
    # 3 pairs, identical seeds/mode/tempo/instrument. Held-out human references
    # are diagnostics only (no reference MIDI/audio distributed).
    for j in range(3):
        for weight in (0.,.7):
            x=sample(model,j%2,a.seed+j,weight)
            # Reject exact copies of any 8-bar melody window (not proof of novelty).
            if any(signature(x)==signature(y) for _,_,xs in data for y in xs):
                print("Rejected exact melody copy",j,weight);continue
            ident=hashlib.sha256(f"chorale:{a.seed+j}:{weight}".encode()).hexdigest()[:16]
            row=render_score(x,ident,a.out)
            row.update(model="JointLM/"+("motion" if weight else "joint"),seed=a.seed+j,mode=j%2)
            tracks.append(row);print("VALID",row,flush=True)
    if not tracks:raise RuntimeError("no novel candidates")
    random.Random(a.seed).shuffle(tracks)
    payload=dict(version=1,batch="chorale-"+str(a.seed),tracks=tracks,
                 reference_statistics=[stats(x) for _,_,xs in val for x in xs])
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8")
    html=html.replace('__CATALOG__',json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    html=html.replace('["groove","グルーヴ感"]','["horizontal","旋律・各声部の横の流れ"]').replace('["genre","ジャンルらしさ"]','["vertical","和声・ベースとの縦の関係"]')
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("Valid candidates:",len(tracks),flush=True)
if __name__=="__main__":main()
