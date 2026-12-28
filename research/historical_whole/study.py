#!/usr/bin/env python3
"""Whole-movement historical curriculum, independent of the accepted generator.
Chronological score study, not literal audio listening. Same-work future
retrieval probes long-range structure without using composer/position labels.
"""
import argparse,copy,hashlib,json,random,re,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"history"))
import curriculum as hc
STAGES=("early","corelli","baroque","classical","beethoven","romantic","tchaikovsky")
EARLY=[
dict(stage="early",name="frescobaldi_fiori_musicali",revision="e17de917111e900929db785bfa2d0313968ca5d4",url="https://github.com/DCMLab/frescobaldi_fiori_musicali"),
dict(stage="corelli",name="corelli",revision="5d58a0f3982da87de3d1e74cf1808c807d72fafb",url="https://github.com/DCMLab/corelli")]
DIM=32
def group(src,name):
    if src=="corelli":
        m=re.match(r"op\d+n\d+",name);return m[0] if m else name
    if src=="frescobaldi_fiori_musicali":
        # The three masses form independent groups when identifiable.
        # Preserve the printed movement numbering as the grouping key.
        return name.split(".")[0]
    return hc.work_group(src,name)
def feature_rows(path,hpath):
    rows=hc.read_tsv(path);harmony=hc.read_tsv(hpath)
    notes=defaultdict(list);hars=defaultdict(list);root=0
    for h in harmony:
        v=hc.tonic_pc(hc.field(h,"globalkey"))
        if v is not None:root=v;break
    for h in harmony:
        mc=hc.num(h.get("mc"));a=hc.num(h.get("mc_onset"));meter=hc.num(h.get("timesig"))
        if mc is not None and a is not None:
            hars[int(mc)].append((a/max(.125,meter or 1),h))
    for r in rows:
        mc=hc.num(r.get("mc"));a=hc.num(r.get("mc_onset"));p=hc.num(r.get("midi"))
        dur=hc.num(r.get("duration_qb"));meter=hc.num(r.get("timesig"))
        if None in (mc,a,p,dur,meter) or meter<=0 or dur<=0 or not 0<=p<=127:continue
        notes[int(mc)].append((a/meter,int(p),dur/(4*meter),str(r.get("staff")),str(r.get("voice"))))
    if not notes:return None
    begin=min(notes);end=max(notes);measures=[]
    # Preserve silent intervening measures and chronological notated order.
    # 8 metric bins per measure, 2 measures per block. All parts contribute.
    prev=None
    for mc in range(begin,end+1):
        z=np.zeros((8,DIM),np.float32);ev=notes[mc]
        for a,p,d,staff,voice in ev:
            i=max(0,min(7,int(a*8+1e-6)));pc=(p-root)%12
            z[i,pc]+=1;z[i,12+pc]+=min(2.,d)
        for i in range(8):
            e=[(a,p,d,s,v) for a,p,d,s,v in ev if max(0,min(7,int(a*8+1e-6)))==i]
            if e:
                ps=np.array([p for a,p,d,s,v in e]);z[i,24]=np.log1p(len(ps));z[i,25]=ps.mean()/127
                z[i,26]=(ps.max()-ps.min())/127;z[i,27]=len(set((s,v) for a,p,d,s,v in e))/8
                z[i,28]=(ps.max()-prev)/24 if prev is not None else 0;prev=ps.max()
        for a,h in hars[mc]:
            i=max(0,min(7,int(a*8+1e-6)))
            z[i,29]+=int(hc.field(h,"chord")!="none")
            z[i,30]+=int(hc.field(h,"cadence")!="none")
            z[i,31]+=int(hc.field(h,"phraseend")!="none")
        z[:,:24]=np.log1p(z[:,:24]);z[:,28:]=np.clip(z[:,28:],-3,3)
        measures.append(z)
    if len(measures)%2:measures.append(np.zeros((8,DIM),np.float32))
    # No independent fixed windows: blocks stay attached to their entire
    # movement, and the recurrent state is never reset within the movement.
    return np.stack(measures).reshape(-1,16*DIM)
def source_data(root):
    srcs=EARLY+json.loads(hc.MANIFEST.read_text())["sources"]
    train=defaultdict(list);valid=defaultdict(list);audit=[]
    for src in srcs:
        d=hc.get_source(src,root);pieces=[];short=0
        for p in sorted((d/"notes").glob("*.notes.tsv")):
            n=p.name.removesuffix(".notes.tsv");h=d/"harmonies"/(n+".harmonies.tsv")
            if not h.exists():continue
            x=feature_rows(p,h)
            if x is None or len(x)<6:short+=1;continue
            pieces.append((n,x))
        groups=sorted(set(group(src["name"],n) for n,x in pieces),key=lambda s:hashlib.sha256((src["name"]+s).encode()).hexdigest())
        if len(groups)<2:raise ValueError("not enough groups: "+src["name"])
        held=set(groups[::5]);s=STAGES.index(src["stage"])
        for n,x in pieces:
            dest=valid if group(src["name"],n) in held else train
            dest[s].append((src["name"]+"/"+n,x))
        row=dict(source=src["name"],stage=src["stage"],revision=src["revision"],usable=len(pieces),short_excluded=short,
                 heldout_groups=sorted(held),train_groups=sorted(set(groups)-held),blocks=sum(len(x) for n,x in pieces))
        audit.append(row);print("WHOLE SCORE CORPUS",json.dumps(row),flush=True)
    return train,valid,audit
class Stage(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(16*DIM,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,64))
        self.recur=nn.GRU(128,64,batch_first=True)
        self.q=nn.Linear(64,64);self.k=nn.Linear(64,64)
    def forward(self,x,lower):
        e=self.local(x)
        z,_=self.recur(torch.cat([e,lower],-1)[None])
        return z[0]+lower,e
class Historical(nn.Module):
    def __init__(self):
        super().__init__();self.layers=nn.ModuleList(Stage() for _ in STAGES)
    def encode(self,x,stage):
        h=torch.zeros((len(x),64),dtype=x.dtype)
        for j in range(stage+1):h,e=self.layers[j](x,h)
        return h,e
    def keys(self,x,stage):
        return F.normalize(self.layers[stage].k(self.layers[stage].local(x)),dim=-1)
    def query(self,h,stage):
        return F.normalize(self.layers[stage].q(h),dim=-1)
def trials(x,seed,max_trials):
    n=len(x);r=random.Random(seed);pairs=[]
    # Match distractors on basic activity/register, to avoid solving
    # the task merely by finding the next loud or dense passage.
    raw=x.reshape(n,16,DIM);v=raw[:,:,24:28].mean(1)
    for h in (1,4):
        for t in range(n-h):
            target=t+h;options=[j for j in range(t+1,n) if j!=target and abs(j-target)>=1]
            if len(options)<3:continue
            opts=sorted(options,key=lambda j:float(np.linalg.norm(v[j]-v[target])))[:min(8,len(options))]
            neg=r.sample(opts,3);pairs.append((t,h,[target]+neg))
    if len(pairs)>max_trials:pairs=r.sample(pairs,max_trials)
    return pairs
def run(model,pieces,stage,seed,opt=None):
    rng=random.Random(seed);order=list(range(len(pieces)))
    if opt:rng.shuffle(order)
    model.train(opt is not None)
    totals=defaultdict(lambda:np.zeros(6))
    for idx in order:
        name,raw=pieces[idx];items=trials(raw,seed+idx,48 if opt else 14)
        if not items:continue
        x=torch.from_numpy(raw);ts=torch.tensor([t for t,h,ids in items]);ids=torch.tensor([ids for t,h,ids in items])
        with torch.set_grad_enabled(opt is not None):
            h,_=model.encode(x,stage);q=model.query(h[ts],stage);k=model.keys(x,stage)[ids]
            scores=(q[:,None]*k).sum(-1)*8
            loss=F.cross_entropy(scores,torch.zeros(len(items),dtype=torch.long))
            if opt:
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.layers[stage].parameters(),1);opt.step()
        if opt:
            for i,(_,hh,_) in enumerate(items):
                totals[hh][:3]+=[1,int(scores[i].argmax()==0),float(-scores[i].detach().log_softmax(0)[0])]
            continue
        # Identical candidate set; keep the final observed block intact.
        # Shuffle ONLY the actual past, never expose future context.
        with torch.no_grad():
            all_keys=model.keys(x,stage)
            for i,(t,hh,inds) in enumerate(items):
                local,_=model.encode(x[t:t+1],stage);local=model.query(local[-1],stage)
                perm=list(range(t));rng.shuffle(perm)
                sh,_=model.encode(x[perm+[t]],stage);sh=model.query(sh[-1],stage)
                a=all_keys[inds]
                l=(local[None]*a).sum(-1);s=(sh[None]*a).sum(-1)
                near=torch.linalg.vector_norm(x[inds]-x[t],dim=-1)
                totals[hh]+=[1,int(scores[i].argmax()==0),float(-scores[i].log_softmax(0)[0]),int(l.argmax()==0),int(s.argmax()==0),int(near.argmin()==0)]
    return {str(h):dict(trials=int(z[0]),accuracy=float(z[1]/z[0]),nll=float(z[2]/z[0]),local=float(z[3]/z[0]),shuffled_past=float(z[4]/z[0]),nearest=float(z[5]/z[0])) for h,z in totals.items() if z[0]}
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,default=Path("historical-whole-data"));p.add_argument("--out",type=Path,default=Path("historical-whole-study"));p.add_argument("--epochs",type=int,default=4);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(8201);a.out.mkdir(parents=True,exist_ok=False)
    train,valid,audit=source_data(a.data);model=Historical();report=[]
    for stage,name in enumerate(STAGES):
        assert train[stage] and valid[stage],name
        # Real frozen ancestral layers are executed in every later stage.
        for j,l in enumerate(model.layers):l.requires_grad_(j==stage)
        prior={k:v.clone() for k,v in model.state_dict().items() if int(k.split(".")[1])<stage}
        opt=torch.optim.AdamW(model.layers[stage].parameters(),lr=.0015)
        for e in range(a.epochs):
            tr=run(model,train[stage],stage,8201+e,opt)
            print("WHOLE STAGE TRAIN",name,e+1,json.dumps(tr),flush=True)
        result=run(model,valid[stage],stage,9281)
        assert result and all(torch.equal(model.state_dict()[k],v) for k,v in prior.items())
        row=dict(stage=name,train_movements=len(train[stage]),validation_movements=len(valid[stage]),heldout=result)
        report.append(row);print("WHOLE STAGE RESULT",json.dumps(row),flush=True)
        torch.save(dict(stage=stage,state=model.state_dict(),stages=STAGES),a.out/(name+".pt"))
        (a.out/"evaluation.json").write_text(json.dumps(dict(corpus=audit,stages=report),indent=2))
    print("PASS: whole-movement curriculum with frozen active ancestors and same-work heldout retrieval",flush=True)
if __name__=="__main__":main()
