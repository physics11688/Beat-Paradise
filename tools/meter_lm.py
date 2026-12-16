#!/usr/bin/env python3
"""JointLM v2: learn pitch and rhythm jointly, with explicit metrical context.
Private diagnostic on human Bach chorales; no production changes.
"""
import argparse, collections, hashlib, json, math, random, subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from music21 import corpus, note, meter
import pretty_midi
from composer_ai import ROOT
from render_audio import inspect, SF

RES=4
BARS=8
METERS=("4/4","3/4","2/2","6/8")
BEATS=(4,3,2,2)
UNITS=(4,4,8,6) # sixteenth ticks per metrical beat
BITS=np.array([1,2,4,8],dtype=np.int64)
MAX_T=128

def extract():
    data=[];fail=[]
    for name in corpus.chorales.Iterator(returnType="filename"):
        try:
            s=corpus.parse(name)
            if len(s.parts)!=4:continue
            sigs={ts.ratioString for ts in s.recurse().getElementsByClass(meter.TimeSignature)}
            if len(sigs)!=1 or next(iter(sigs)) not in METERS:continue
            mid=METERS.index(next(iter(sigs)));bar_ticks=BEATS[mid]*UNITS[mid]
            key=s.analyze("key")
            if key.mode not in ("major","minor"):continue
            k=key.tonic.pitchClass;trans=-(k if k<=6 else k-12)
            n_ticks=round(float(s.highestTime)*RES)
            if n_ticks<bar_ticks*BARS:continue
            pitch=np.full((n_ticks,4),-1,dtype=np.int16)
            on=np.zeros((n_ticks,4),dtype=bool)
            for r,part in enumerate(reversed(s.parts)):
                for n in part.flatten().notesAndRests:
                    if not isinstance(n,(note.Note,note.Rest)):raise ValueError("polyphonic voice")
                    aa=float(n.offset)*RES;bb=float(n.offset+n.duration.quarterLength)*RES
                    a=round(aa);b=round(bb)
                    if max(abs(a-aa),abs(b-bb))>1e-5:raise ValueError("off grid")
                    if a<0 or b>n_ticks or b<=a:continue
                    if isinstance(n,note.Rest):continue
                    if (pitch[a:b,r]>=0).any():raise ValueError("overlap")
                    p=int(n.pitch.midi)+trans
                    if not 0<=p<=127:raise ValueError("pitch range")
                    pitch[a:b,r]=p
                    if n.tie is None or n.tie.type=="start":on[a,r]=True
            # A change of pitch or a release into rest is an event;
            # separate repeated-note attacks from ties.
            on[1:] |= pitch[1:]!=pitch[:-1]
            on[0]=True
            measures=list(s.parts[0].getElementsByClass("Measure"))
            starts={round(float(m.offset)*RES) for m in measures if abs(float(m.duration.quarterLength)*RES-bar_ticks)<1e-5}
            windows=[]
            for a in sorted(starts):
                if not all(a+j*bar_ticks in starts for j in range(BARS)):continue
                b=a+BARS*bar_ticks
                if b>n_ticks:continue
                x=pitch[a:b].copy();o=on[a:b].copy();o[0]=True
                if (x>=0).sum()<len(x)*3.5:continue
                windows.append((x,o))
            if windows:data.append((str(name),mid,int(key.mode=="minor"),windows))
        except Exception as e:fail.append((str(name),str(e)))
    return data,fail

def signature(x):
    return tuple(np.diff(x[:,3].astype(int)))

def split(data):
    parent=list(range(len(data)))
    def root(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for i,(_,m,k,ws) in enumerate(data):
        for x,o in ws:
            sig=(m,signature(x))
            if sig in seen:parent[root(i)]=root(seen[sig])
            else:seen[sig]=i
    groups=collections.defaultdict(list)
    for i,v in enumerate(data):groups[root(i)].append(v)
    train=[];valid=[]
    # stratified by meter (groups cannot span meters due to signature above)
    for mid in range(len(METERS)):
        g=[v for v in groups.values() if v[0][1]==mid]
        g.sort(key=lambda z:hashlib.sha256(z[0][0].encode()).hexdigest())
        for i,z in enumerate(g):
            (valid if len(g)>1 and i%6==0 else train).extend(z)
    return train,valid

def ages(o):
    a=np.zeros(o.shape,dtype=np.int64)
    for t in range(1,len(o)):a[t]=np.where(o[t],0,a[t-1]+1)
    return np.minimum(a,64)

def sequences(data,lookup):
    result=collections.defaultdict(list)
    for name,mid,mode,ws in data:
        for x,o in ws:
            y=torch.tensor([lookup.get(tuple(row),-100) for row in x])
            mask=torch.tensor(o@BITS)
            result[mid].append((y,mask,torch.tensor(ages(o)),mode))
    return result

class MeterLM(nn.Module):
    def __init__(self,states,width=128):
        super().__init__()
        self.register_buffer("states",torch.tensor([(-1,)*4]+states,dtype=torch.long))
        self.pitch=nn.Embedding(129,24)
        self.proj=nn.Linear(96,width)
        self.state=nn.Embedding(len(states)+1,width)
        self.mask=nn.Embedding(16,width)
        self.age=nn.Embedding(65,12)
        self.ageproj=nn.Linear(48,width)
        self.meter=nn.Embedding(len(METERS),width)
        self.mode=nn.Embedding(2,width)
        self.bar=nn.Embedding(BARS,width)
        self.beat=nn.Embedding(4,width)
        self.sub=nn.Embedding(8,width)
        self.phase=nn.Embedding(16,width)
        self.gru=nn.GRU(width,width,2,batch_first=True,dropout=.1)
        self.rhythm=nn.Linear(width,16)
        self.rhythm_cond=nn.Embedding(16,width)
        self.head=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,len(states)+1))
    def context(self,prev,pmask,age,mode,mid,h=None,offset=0):
        pos=torch.arange(offset,offset+prev.shape[1],device=prev.device)
        unit=UNITS[mid];bar_ticks=BEATS[mid]*unit
        z=self.state(prev)+self.proj(self.pitch(self.states[prev]+1).flatten(-2))
        z=z+self.mask(pmask)+self.ageproj(self.age(age).flatten(-2))
        z=z+self.mode(mode)[:,None]+self.meter.weight[mid]+self.bar(pos//bar_ticks)
        z=z+self.beat((pos%bar_ticks)//unit)+self.sub(pos%unit)+self.phase(pos%bar_ticks)
        return self.gru(z,h)
    def pitch_logits(self,h,mask):
        return self.head(torch.cat([h,self.rhythm_cond(mask)],dim=-1))
    def forward(self,prev,pmask,age,mode,mid,targetmask):
        h,_=self.context(prev,pmask,age,mode,mid)
        return self.rhythm(h),self.pitch_logits(h,targetmask)

def shift(x,fill=0):
    return torch.cat([torch.full_like(x[:,:1],fill),x[:,:-1]],1)

def epoch(model,data,opt=None):
    model.train(opt is not None);rh_sum=pi_sum=0.;rh_n=pi_n=0
    batches=[(mid,ids) for mid,items in data.items()
             for ids in (torch.randperm(len(items)) if opt else torch.arange(len(items))).split(12)]
    if opt:random.shuffle(batches)
    for mid,ids in batches:
        items=[data[mid][int(i)] for i in ids]
        y,m,a=[torch.stack([x[j] for x in items]) for j in range(3)]
        mode=torch.tensor([x[3] for x in items])
        prev=shift(y).clamp_min(0)
        with torch.set_grad_enabled(opt is not None):
            rh,pi=model(prev,shift(m),shift(a),mode,mid,m)
            rloss=F.cross_entropy(rh.flatten(0,1),m.flatten(),reduction="sum")
            # No new event -> previous sonority continues exactly; don't spend
            # the pitch objective predicting copies of the same frame.
            target=y.masked_fill(m==0,-100)
            ploss=F.cross_entropy(pi.flatten(0,1),target.flatten(),ignore_index=-100,reduction="sum")
            nr=m.numel();npitch=int((target>=0).sum())
            if opt:
                opt.zero_grad();(rloss/nr+ploss/max(npitch,1)).backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        rh_sum+=float(rloss.detach());pi_sum+=float(ploss.detach());rh_n+=nr;pi_n+=npitch
    return dict(rhythm_nll=rh_sum/max(rh_n,1),pitch_event_nll=pi_sum/max(pi_n,1))

def draw(z,rng,k=None,temperature=1.):
    if k is None:return int(torch.multinomial((z/temperature).softmax(-1),1,generator=rng))
    v,i=z.topk(min(k,len(z)))
    return int(i[torch.multinomial((v/temperature).softmax(-1),1,generator=rng)])

@torch.inference_mode()
def sample(model,mid,mode,seed):
    model.eval();rng=torch.Generator().manual_seed(seed)
    prev=torch.zeros((1,1),dtype=torch.long);pm=torch.zeros_like(prev)
    age=torch.zeros((1,1,4),dtype=torch.long);h=None;xs=[];os=[]
    for t in range(BARS*BEATS[mid]*UNITS[mid]):
        z,h=model.context(prev,pm,age,torch.tensor([mode]),mid,h,t)
        r=model.rhythm(z)[0,0]
        mask=15 if t==0 else draw(r,rng,temperature=.95)
        bits=torch.tensor([(mask>>i)&1 for i in range(4)],dtype=torch.bool)
        if t and mask==0:idx=int(prev.item())
        else:
            p=model.pitch_logits(z,torch.tensor([[mask]]))[0,0].clone();p[0]=-torch.inf
            if t:
                # Hold means hold: voices without an event cannot change pitch.
                legal=((model.states==model.states[prev.item()]) | bits).all(-1)
                p[~legal]=-torch.inf
            idx=draw(p,rng,k=16,temperature=.9)
        new=model.states[idx].numpy().copy()
        xs.append(new);os.append(bits.numpy().copy())
        prev=torch.tensor([[idx]]);pm=torch.tensor([[mask]])
        age=torch.where(bits.view(1,1,4),torch.zeros_like(age),age+1).clamp_max(64)
    return np.array(xs),np.array(os)

def events(x,o):
    result=[]
    for r in range(4):
        a=0
        while a<len(x):
            b=a+1
            while b<len(x) and not o[b,r] and x[b,r]==x[a,r]:b+=1
            if x[a,r]>=0:result.append((r,a,int(x[a,r]),b-a))
            a=b
    return result

def diagnostics(x,o,mid):
    ev=events(x,o);bar=BEATS[mid]*UNITS[mid]
    phase=[0]*bar
    for r,t,p,d in ev:phase[t%bar]+=1
    melody=[(t,p,d) for r,t,p,d in ev if r==3]
    durations=collections.Counter(d for r,t,p,d in ev)
    iois=collections.Counter(b[0]-a[0] for a,b in zip(melody,melody[1:]))
    return dict(note_count=len(ev),soprano_notes=len(melody),distinct_sonorities=len(set(map(tuple,x.tolist()))),
                onset_phase=phase,duration_hist=dict(sorted(durations.items())),
                soprano_ioi_hist=dict(sorted(iois.items())),
                soprano_large_leaps=sum(abs(b[1]-a[1])>7 for a,b in zip(melody,melody[1:])),
                repeated_pitch_attacks=sum(a[1]==b[1] for a,b in zip(melody,melody[1:])))

def render(x,o,mid,ident,out):
    pm=pretty_midi.PrettyMIDI(initial_tempo=96)
    num,den=map(int,METERS[mid].split("/"));pm.time_signature_changes=[pretty_midi.TimeSignature(num,den,0)]
    pm.instruments=[pretty_midi.Instrument(19,name=n) for n in ("Bass","Tenor","Alto","Soprano")]
    seconds_per_tick=60/96/RES
    for r,t,p,d in events(x,o):
        pm.instruments[r].notes.append(pretty_midi.Note([76,63,66,82][r],p,t*seconds_per_tick,(t+d*.98)*seconds_per_tick))
    total=len(x)*seconds_per_tick
    m=out/"midi"/(ident+".mid");w=out/(ident+".wav");a=out/"audio"/(ident+".mp3")
    pm.write(str(m))
    subprocess.run(["fluidsynth","-ni","-R","0","-C","0","-g","0.6","-r","44100","-F",str(w),str(SF),str(m)],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(w),"-af",f"apad,loudnorm=I=-18:TP=-1.5:LRA=11","-t",str(total+.35),"-c:a","libmp3lame","-b:a","160k",str(a)],check=True)
    w.unlink();peak,rms,duration=inspect(a)
    if not .002<peak<.95 or abs(duration-total)>.8:raise ValueError("render validation")
    return dict(id=ident,genre="chorale / "+METERS[mid],audio="audio/"+a.name,midi="midi/"+m.name,
                duration=duration,metrics=diagnostics(x,o,mid))

def self_test():
    x=np.array([[60]*4,[60]*4,[60]*4,[-1]*4,[60]*4])
    o=np.array([[1]*4,[0]*4,[1]*4,[1]*4,[1]*4],dtype=bool)
    assert [e[3] for e in events(x,o) if e[0]==0]==[2,1,1]
    assert ages(o)[:,0].tolist()==[0,1,0,0,0]
    model=MeterLM([(60,60,60,60),(55,60,64,67),(-1,60,64,67)],width=32)
    xx,oo=sample(model,1,0,7)
    assert xx.shape==(96,4) and np.all((xx[1:]==xx[:-1])|oo[1:])
    print("PASS: ties/reattacks/rests, elapsed duration, 3/4 length, hold constraint")

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("meter-audition"))
    p.add_argument("--epochs",type=int,default=32);p.add_argument("--seed",type=int,default=20261216)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();torch.manual_seed(a.seed);torch.set_num_threads(4);random.seed(a.seed)
    self_test()
    if a.self_test:return
    data,fail=extract();tr,va=split(data)
    if len(tr)<30 or len(va)<5:raise ValueError(f"insufficient data {len(tr)}/{len(va)}")
    states=sorted({tuple(row) for _,_,_,ws in tr for x,o in ws for row in x})
    lookup={s:i+1 for i,s in enumerate(states)}
    train=sequences(tr,lookup);valid=sequences(va,lookup)
    counts={METERS[m]:dict(train_works=sum(z[1]==m for z in tr),valid_works=sum(z[1]==m for z in va),
                           train_windows=len(train.get(m,[])),valid_windows=len(valid.get(m,[]))) for m in range(len(METERS))}
    print("Corpus",counts,"states",len(states),flush=True)
    model=MeterLM(states);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    hist=[];best=float("inf");best_state=None
    for i in range(a.epochs):
        t=epoch(model,train,opt);v=epoch(model,valid)
        row=dict(epoch=i+1,train=t,validation=v);hist.append(row);print(row,flush=True)
        score=v["rhythm_nll"]+v["pitch_event_nll"]
        if score<best:best=score;best_state={k:t.detach().clone() for k,t in model.state_dict().items()}
    model.load_state_dict(best_state)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    torch.save(dict(state=model.state_dict(),states=states,meters=METERS),a.out/"model.pt")
    validation=[x[0] for v in valid.values() for x in v]
    report=dict(source="music21 Bach chorales",counts=counts,history=hist,states=len(states),
                unknown_validation=sum(int((x<0).sum()) for x in validation)/sum(x.numel() for x in validation),
                train_works=[x[0] for x in tr],validation_works=[x[0] for x in va],failures=fail)
    (a.out/"training.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    tracks=[];rejected=[]
    for mid in sorted(train):
        # Only generate for adequately represented meters; no claims for unseen meters.
        if counts[METERS[mid]]["train_works"]<5:continue
        for j in range(3):
            for attempt in range(6):
                seed=a.seed+1000*mid+10*j+attempt
                x,o=sample(model,mid,j%2,seed);d=diagnostics(x,o,mid)
                if d["soprano_notes"]<5 or d["distinct_sonorities"]<4:
                    rejected.append(dict(meter=METERS[mid],seed=seed,reason="static output"));continue
                if any(signature(x)==signature(y) for _,m,k,ws in data if m==mid for y,oo in ws):
                    rejected.append(dict(meter=METERS[mid],seed=seed,reason="exact melody window match"));continue
                ident=hashlib.sha256(f"meter:{mid}:{seed}".encode()).hexdigest()[:16]
                row=render(x,o,mid,ident,a.out);row.update(model="JointLM-v2-meter",seed=seed,mode=j%2)
                tracks.append(row);print("VALID",row,flush=True);break
    if not tracks:raise RuntimeError("no candidates")
    random.Random(a.seed).shuffle(tracks)
    refs={METERS[m]:[diagnostics(x,o,m) for _,mm,k,ws in va if mm==m for x,o in ws] for m in range(len(METERS))}
    payload=dict(version=1,batch="meter-"+str(a.seed),tracks=tracks,rejected=rejected,reference_statistics=refs)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8")
    html=html.replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    html=html.replace('["groove","グルーヴ感"]','["meter","拍子・拍節の自然さ"]').replace('["genre","ジャンルらしさ"]','["timing","発音間隔・音価の自然さ"]').replace('["arrangement","伴奏・編曲"]','["vertical","声部・和声の関係"]')
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("Valid candidates:",len(tracks),"rejected:",len(rejected),flush=True)
if __name__=="__main__":main()
