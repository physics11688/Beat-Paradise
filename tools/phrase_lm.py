#!/usr/bin/env python3
"""Trial 5: phrase -> bar rhythm -> joint voice-leading.
Human-score-derived rhythm planner and a shared-feature neural pitch decoder.
"""
import argparse, collections, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from music21 import corpus, note, meter, expressions
from composer_ai import ROOT
from meter_lm import METERS, BEATS, UNITS, RES, BITS, ages, events, diagnostics, render

def bar_ticks(mid): return BEATS[mid]*UNITS[mid]

def extract():
    data=[];failed=[]
    for name in corpus.chorales.Iterator(returnType="filename"):
        try:
            s=corpus.parse(name)
            if len(s.parts)!=4:continue
            sigs={z.ratioString for z in s.recurse().getElementsByClass(meter.TimeSignature)}
            if len(sigs)!=1 or next(iter(sigs)) not in METERS:continue
            mid=METERS.index(next(iter(sigs))); bt=bar_ticks(mid)
            key=s.analyze("key")
            if key.mode not in ("major","minor"):continue
            k=key.tonic.pitchClass; trans=-(k if k<=6 else k-12)
            measures=list(s.parts[0].getElementsByClass("Measure"))
            full=[m for m in measures if abs(float(m.duration.quarterLength)*RES-bt)<1e-6]
            if not full:continue
            origin=round(float(full[0].offset)*RES)
            n=round(float(s.highestTime)*RES)
            x=np.full((n,4),-1,dtype=np.int16);o=np.zeros((n,4),dtype=bool)
            ends=set()
            for r,part in enumerate(reversed(s.parts)):
                for z in part.flatten().notesAndRests:
                    if not isinstance(z,(note.Note,note.Rest)):raise ValueError("nonmonophonic voice")
                    aa=float(z.offset)*RES;bb=float(z.offset+z.duration.quarterLength)*RES
                    a,b=round(aa),round(bb)
                    if max(abs(aa-a),abs(bb-b))>1e-5:raise ValueError("off-grid")
                    if a<0 or b>n or b<=a:continue
                    if isinstance(z,note.Rest):continue
                    if (x[a:b,r]>=0).any():raise ValueError("overlap")
                    p=int(z.pitch.midi)+trans
                    if not 0<=p<=127:raise ValueError("range")
                    x[a:b,r]=p
                    if z.tie is None or z.tie.type=="start":o[a,r]=True
                    if r==3 and any(isinstance(e,expressions.Fermata) for e in z.expressions):
                        ends.add(b)
            o[1:] |= x[1:]!=x[:-1];o[0]=True
            # Soprano fermata endpoints are a practical annotation proxy,
            # not a universal definition of a musical phrase.
            phrases=[];a=0
            for b in sorted(ends):
                xx=x[a:b].copy();oo=o[a:b].copy()
                if bt<=b-a<=8*bt and (xx>=0).sum()>=len(xx)*3.5:
                    phrases.append(dict(start=a,phase=(a-origin)%bt,x=xx,o=oo))
                a=b
            if phrases:data.append((str(name),mid,int(key.mode=="minor"),phrases))
        except Exception as e:failed.append((str(name),str(e)))
    return data,failed

def signature(x):
    return tuple(np.diff(x[:,3].astype(int)))

def split(data):
    # Group exact transposition-invariant phrase matches, even across meter.
    parent=list(range(len(data)))
    def root(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for i,(_,mid,mode,ps) in enumerate(data):
        for p in ps:
            sig=signature(p["x"])
            if sig in seen:parent[root(i)]=root(seen[sig])
            else:seen[sig]=i
    groups=collections.defaultdict(list)
    for i,w in enumerate(data):groups[root(i)].append(w)
    g=sorted(groups.values(),key=lambda z:hashlib.sha256(z[0][0].encode()).hexdigest())
    tr=[];va=[]
    for i,z in enumerate(g):(va if i%6==0 else tr).extend(z)
    return tr,va

def density(o):
    # Event density includes both attacks and releases; 0..16 events/quarter.
    return min(16,int(round(np.count_nonzero(o)/max(len(o),1)*RES)))

def sections(length,phase,mid):
    bt=bar_ticks(mid);a=0
    while a<length:
        ph=(phase+a)%bt;b=min(length,a+bt-ph)
        region=(1 if a==0 else 0)+(2 if b==length else 0)
        yield a,b,ph,region
        a=b

class Planner:
    def __init__(self,works):
        self.lengths=collections.defaultdict(list)
        self.patterns=collections.defaultdict(list)
        for _,mid,mode,ps in works:
            for p in ps:
                o=p["o"];phase=p["phase"];pd=density(o);prev=-1
                self.lengths[mid,phase].append((len(o),pd))
                for a,b,ph,reg in sections(len(o),phase,mid):
                    block=o[a:b];bd=density(block)
                    self.patterns[mid,ph,b-a].append((reg,pd,prev,bd,block.copy()))
                    prev=bd

    def plan(self,mid,num,seed):
        rng=random.Random(seed);phase=0;result=[]
        for _ in range(num):
            options=[(n,d) for n,d in self.lengths.get((mid,phase),[])
                     if (mid,(phase+n)%bar_ticks(mid)) in self.lengths or len(result)==num-1]
            if not options:raise ValueError("no supported phrase continuation")
            n,pd=rng.choice(options);blocks=[];prev=-1
            for a,b,ph,reg in sections(n,phase,mid):
                pool=self.patterns[mid,ph,b-a]
                # Conditional empirical resampling; exact match when possible,
                # nearest observed density context otherwise. No fixed note quota.
                best=min((int(r!=reg),abs(d-pd),abs(v-prev)) for r,d,v,bd,o in pool)
                eligible=[(bd,o) for r,d,v,bd,o in pool
                          if (int(r!=reg),abs(d-pd),abs(v-prev))==best]
                prev,o=rng.choice(eligible);blocks.append(o.copy())
            result.append(dict(phase=phase,o=np.concatenate(blocks),density=pd))
            phase=(phase+n)%bar_ticks(mid)
        return result

def features(p,mid):
    o=p["o"];n=len(o);t=np.arange(n);pd=density(o)
    phase=(p["phase"]+t)%bar_ticks(mid)
    bd=np.zeros(n,dtype=np.int64)
    for a,b,ph,reg in sections(n,p["phase"],mid):bd[a:b]=density(o[a:b])
    mask=o@BITS
    nxt=np.concatenate([mask[1:],np.zeros(1,dtype=np.int64)])
    # known high-level plan, including distance to phrase end
    return np.stack([phase,np.minimum(15,t*16//n),np.minimum(128,n-1-t),
                     np.full(n,min(n,128)),np.full(n,pd),bd,mask,nxt],axis=-1)

def examples(works,lookup):
    out=[]
    for name,mid,mode,ps in works:
        block=[]
        def emit(ps):
            if not ps:return
            x=np.concatenate([p["x"] for p in ps]);o=np.concatenate([p["o"] for p in ps]).copy()
            o[0]=True
            fs=np.concatenate([features(p,mid) for p in ps])
            fs[0,6]=15
            y=np.array([lookup.get(tuple(z),-100) for z in x],dtype=np.int64)
            out.append((torch.tensor(x,dtype=torch.long),torch.tensor(o@BITS),
                        torch.tensor(ages(o)),torch.tensor(fs),torch.tensor(y),mid,mode))
        for p in ps:
            if block and (len(block)>=3 or block[-1]["start"]+len(block[-1]["x"])!=p["start"]):
                emit(block);block=[]
            block.append(p)
        emit(block)
    return out

class PhraseLM(nn.Module):
    def __init__(self,states,width=72):
        super().__init__()
        st=torch.tensor(states,dtype=torch.long)
        self.register_buffer("states",st)
        self.register_buffer("state_pitch",st+1)
        pairs=[(0,1),(1,2),(2,3),(0,3)]
        self.register_buffer("pairs",torch.stack([
            torch.where((st[:,a]<0)|(st[:,b]<0),73,(st[:,b]-st[:,a]).clamp(-36,36)+36)
            for a,b in pairs],dim=0))
        self.pitch=nn.Embedding(129,16)
        self.pitchproj=nn.Linear(64,width)
        self.age=nn.Embedding(65,8)
        self.ageproj=nn.Linear(32,width)
        self.prev_mask=nn.Embedding(16,width)
        self.meter=nn.Embedding(len(METERS),width)
        self.mode=nn.Embedding(2,width)
        self.plan=nn.ModuleList(nn.Embedding(n,12) for n in (16,16,129,129,17,17,16,16))
        self.planproj=nn.Linear(96,width)
        self.drop=nn.Dropout(.2)
        self.gru=nn.GRU(width,width,batch_first=True)
        self.norm=nn.LayerNorm(width)
        self.pitch_out=nn.Linear(width,4*129)
        self.interval_out=nn.Linear(width,4*74)
        self.motion_out=nn.Linear(width,4*50)
    def context(self,prev,mask,age,plan,mid,mode,h=None):
        z=self.pitchproj(self.pitch(prev+1).flatten(-2))+self.ageproj(self.age(age).flatten(-2))
        z=z+self.prev_mask(mask)+self.meter(mid)[:,None]+self.mode(mode)[:,None]
        z=z+self.planproj(torch.cat([e(plan[...,i]) for i,e in enumerate(self.plan)],dim=-1))
        z,h=self.gru(self.drop(z),h)
        return self.norm(z),h
    def scores(self,h,prev,mask,initial):
        # Share output parameters across sonorities; no independent weight
        # vector per one of thousands of rare observed chords.
        p=self.pitch_out(h).reshape(-1,4,129)
        iv=self.interval_out(h).reshape(-1,4,74)
        mv=self.motion_out(h).reshape(-1,4,50)
        z=p[:,0].index_select(1,self.state_pitch[:,0])
        for r in range(1,4):z=z+p[:,r].index_select(1,self.state_pitch[:,r])
        for r in range(4):z=z+.5*iv[:,r].index_select(1,self.pairs[r])
        legal=torch.ones_like(z,dtype=torch.bool)
        for r in range(4):
            a=prev[:,r,None];b=self.states[None,:,r]
            event=((mask>>r)&1).bool()[:,None]
            move=torch.where((a<0)|(b<0),49,(b-a).clamp(-24,24)+24)
            z=z+.35*mv[:,r].gather(1,move)*event
            legal &= (a==b)|event|initial[:,None]
        return z.masked_fill(~legal,-torch.inf),p

def shift(x,fill):
    return torch.cat([torch.full_like(x[:,:1],fill),x[:,:-1]],dim=1)

def batch_items(items):
    B=len(items);T=max(len(z[0]) for z in items)
    x=torch.full((B,T,4),-1,dtype=torch.long);m=torch.zeros(B,T,dtype=torch.long)
    a=torch.zeros(B,T,4,dtype=torch.long);f=torch.zeros(B,T,8,dtype=torch.long)
    y=torch.full((B,T),-100,dtype=torch.long);valid=torch.zeros(B,T,dtype=torch.bool)
    for i,z in enumerate(items):
        n=len(z[0]);x[i,:n],m[i,:n],a[i,:n],f[i,:n],y[i,:n]=z[:5];valid[i,:n]=True
    mid=torch.tensor([z[5] for z in items]);mode=torch.tensor([z[6] for z in items])
    return x,m,a,f,y,valid,mid,mode

def epoch(model,data,opt=None):
    model.train(opt is not None)
    order=torch.randperm(len(data)) if opt else torch.arange(len(data))
    sums=np.zeros(3);counts=np.zeros(3)
    for ids in order.split(8):
        x,m,a,f,y,valid,mid,mode=batch_items([data[int(i)] for i in ids])
        prev=shift(x,-1);initial=torch.zeros_like(valid);initial[:,0]=True
        select=valid&(m!=0)
        with torch.set_grad_enabled(opt is not None):
            h,_=model.context(prev,shift(m,0),shift(a,0),f,mid,mode)
            z,p=model.scores(h[select],prev[select],m[select],initial[select])
            target=y[select];known=target>=0
            # All true held voices are consistent; OOV sonorities are
            # counted but not evaluated in the closed-set joint objective.
            joint=F.cross_entropy(z[known],target[known],reduction="sum") if known.any() else p.sum()*0
            aux=F.cross_entropy(p.reshape(-1,129),(x[select]+1).reshape(-1),reduction="sum")
            nj=int(known.sum());na=int(select.sum())*4
            loss=joint/max(1,nj)+.35*aux/max(1,na)
            if opt:
                if not torch.isfinite(loss):raise ValueError("nonfinite loss")
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        sums += [float(joint.detach()),float(aux.detach()),int((~known).sum())]
        counts += [nj,na,len(target)]
    return dict(joint_nll=float(sums[0]/max(1,counts[0])),voice_nll=float(sums[1]/max(1,counts[1])),
                oov_event_fraction=float(sums[2]/max(1,counts[2])))

@torch.inference_mode()
def sample(model,plan,mid,mode,seed):
    model.eval();rng=torch.Generator().manual_seed(seed)
    o=np.concatenate([p["o"] for p in plan]).copy();o[0]=True
    f=np.concatenate([features(p,mid) for p in plan]);f[0,6]=15
    prev=torch.full((1,1,4),-1,dtype=torch.long);pm=torch.zeros(1,1,dtype=torch.long)
    age=torch.zeros(1,1,4,dtype=torch.long);h=None;xs=[]
    for t,mask in enumerate(o@BITS):
        m=torch.tensor([int(mask)])
        z,h=model.context(prev,pm,age,torch.tensor(f[t:t+1])[None],torch.tensor([mid]),torch.tensor([mode]),h)
        if t and mask==0:new=prev[0,0]
        else:
            logits,_=model.scores(z[0],prev[0],m,torch.tensor([t==0]))
            v,idx=logits[0].topk(min(12,len(model.states)))
            if not torch.isfinite(v[0]):raise ValueError("no legal sonority")
            token=idx[torch.multinomial((v/.9).softmax(0),1,generator=rng)].item()
            new=model.states[token]
        xs.append(new.numpy().copy())
        prev=new.view(1,1,4);pm=m.view(1,1)
        age=torch.where(torch.tensor(o[t]).view(1,1,4),torch.zeros_like(age),age+1).clamp_max(64)
    return np.array(xs),o

def phrase_stats(x,o,plan,mid):
    at=0;result=[]
    for p in plan:
        n=len(p["o"]);xx=x[at:at+n];oo=o[at:at+n]
        ev=events(xx,oo)
        bars=[]
        for a,b,ph,reg in sections(n,p["phase"],mid):
            bars.append(dict(ticks=b-a,bar_phase=ph,events=int(oo[a:b].sum()),
                             soprano_attacks=sum(r==3 and a<=t<b for r,t,pitch,d in ev),
                             fine_notes=sum(a<=t<b and d<RES for r,t,pitch,d in ev)))
        result.append(dict(ticks=n,bars_equivalent=n/bar_ticks(mid),start_phase=p["phase"],
                           event_density=density(oo),bars=bars,final_sonority=xx[-1].tolist()))
        at+=n
    return result

def self_test():
    x=np.tile(np.array([48,55,60,64]),(32,1))
    o=np.zeros((32,4),dtype=bool);o[::4]=True
    p=dict(start=0,phase=0,x=x,o=o)
    assert list(sections(20,12,0))==[(0,4,12,1),(4,20,0,2)]
    planner=Planner([("test",0,0,[p])]);plan=planner.plan(0,3,4)
    assert sum(len(q["o"]) for q in plan)==96
    model=PhraseLM([(48,55,60,64),(50,57,62,65)],width=32)
    xx,oo=sample(model,plan,0,0,5)
    assert np.all((xx[1:]==xx[:-1])|oo[1:]) and len(xx)==96
    assert features(p,0)[-1,2]==0
    # Demonstrate finite, actual gradient update.
    ds=examples([("test",0,0,[p])],{tuple(x[0]):0})
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    before=model.pitch_out.weight.detach().clone()
    report=epoch(model,ds,opt)
    assert torch.isfinite(torch.tensor(report["joint_nll"]))
    assert not torch.equal(before,model.pitch_out.weight)
    print("PASS: phrase/bar boundaries, legal holds, plan length, finite optimizer update",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("phrase-audition"))
    p.add_argument("--epochs",type=int,default=24)
    p.add_argument("--seed",type=int,default=20261216)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(a.seed);random.seed(a.seed)
    self_test()
    if a.self_test:return
    data,failed=extract();tr,va=split(data)
    if len(tr)<40 or len(va)<5:raise RuntimeError(f"insufficient annotated works: {len(tr)}/{len(va)}")
    states=sorted({tuple(z) for _,_,_,ps in tr for p in ps for z in p["x"]})
    lookup={s:i for i,s in enumerate(states)}
    train=examples(tr,lookup);valid=examples(va,lookup)
    counts={METERS[m]:dict(train_works=sum(z[1]==m for z in tr),valid_works=sum(z[1]==m for z in va),
                           train_phrases=sum(len(z[3]) for z in tr if z[1]==m),valid_phrases=sum(len(z[3]) for z in va if z[1]==m))
            for m in range(len(METERS))}
    print("CORPUS",counts,"states",len(states),flush=True)
    model=PhraseLM(states);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    hist=[];best=float("inf");best_state=None;bad=0
    for i in range(a.epochs):
        t=epoch(model,train,opt);v=epoch(model,valid)
        r=dict(epoch=i+1,train=t,validation=v);hist.append(r);print(r,flush=True)
        score=v["joint_nll"]+.35*v["voice_nll"]
        if score<best-1e-4:
            best=score;best_state={k:z.detach().clone() for k,z in model.state_dict().items()};bad=0
        else:bad+=1
        if bad>=4:break
    model.load_state_dict(best_state)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    torch.save(dict(state=model.state_dict(),states=states,meters=METERS),a.out/"model.pt")
    report=dict(counts=counts,history=hist,train_works=[w[0] for w in tr],validation_works=[w[0] for w in va],
                extraction_failures=failed,source="music21 Bach chorales, soprano fermata endpoints",states=len(states))
    (a.out/"training.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    planner=Planner(tr);tracks=[];reject=[]
    refs={METERS[mid]:[phrase_stats(p["x"],p["o"],[p],mid)[0] for _,m,_,ps in va if m==mid for p in ps]
          for mid in range(len(METERS))}
    signatures={signature(p["x"]) for _,_,_,ps in data for p in ps}
    for mid in range(len(METERS)):
        if counts[METERS[mid]]["train_works"]<10 or (mid,0) not in planner.lengths:continue
        for j in range(3):
            for attempt in range(8):
                seed=a.seed+mid*1000+j*10+attempt
                try:
                    plan=planner.plan(mid,3,seed)
                    x,o=sample(model,plan,mid,j%2,seed)
                    d=diagnostics(x,o,mid)
                    if d["soprano_notes"]<8 or d["distinct_sonorities"]<5:raise ValueError("static output")
                    at=0
                    for q in plan:
                        n=len(q["o"])
                        if signature(x[at:at+n]) in signatures:raise ValueError("exact source melody phrase")
                        at+=n
                    ident=hashlib.sha256(f"phrase:{mid}:{seed}".encode()).hexdigest()[:16]
                    row=render(x,o,mid,ident,a.out)
                    row.update(model="PhraseLM-v1",seed=seed,mode=j%2,phrases=phrase_stats(x,o,plan,mid))
                    tracks.append(row);print("VALID",row,flush=True);break
                except (ValueError,RuntimeError) as exc:
                    reject.append(dict(meter=METERS[mid],seed=seed,reason=str(exc)))
                    print("REJECT",METERS[mid],seed,str(exc),flush=True)
    if not tracks:raise RuntimeError("no valid output")
    random.Random(a.seed).shuffle(tracks)
    payload=dict(version=1,batch="phrase-"+str(a.seed),tracks=tracks,rejected=reject,reference_phrases=refs)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8")
    html=html.replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    html=html.replace('["groove","グルーヴ感"]','["bar","小節のまとまり"]').replace('["genre","ジャンルらしさ"]','["phrase","フレーズのまとまり"]').replace('["arrangement","伴奏・編曲"]','["density","フレーズ内の音符の細かさ"]')
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("Valid candidates:",len(tracks),"rejected:",len(reject),flush=True)
if __name__=="__main__":main()
