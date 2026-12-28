#!/usr/bin/env python3
"""Trial 20: a reusable learned relational framework in the generation loop.
Frozen accepted generator, frozen Bach relation layer, bounded contextual layer.
No post-hoc replacement or rejection of entire songs.
"""
import argparse, copy, json, math, random, shutil, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
from phrase_lm import extract,split
sys.path.insert(0,str(ROOT/"research/symphony"))
# The historical module of the same name is not used here.
from lines import Lines,RES,CLASSES,s3_checkout,read,PERC
from audition import load_base,raster,context,penalty,stats,render,generate,N,STEP
from itertools import combinations
# Pair state at each tick: pitch difference, movement of both voices,
# presence, onset/change. Intervals and motion are relative, not composer IDs.
# One learned relation is reused for all voice pairs, regardless of number of parts.
HISTORY=16
def relation(a,b):
    # token pitches MIDI+1, zero rest; vectorized (...,2)
    a=np.asarray(a);b=np.asarray(b)
    both=(b>0).all(-1);valid=(a>0)&(b>0)
    iv=np.where(both,np.clip(b[...,1]-b[...,0],-48,48)/48,0)
    move=np.where(valid,np.clip(b-a,-12,12)/12,0)
    pc=np.where(both,(b[...,1]-b[...,0])%12,12)
    one=np.eye(13,dtype=np.float32)[pc]
    return np.concatenate([iv[...,None],move,(b>0).astype(float),(b!=a).astype(float),one],-1).astype(np.float32)
D=20
def contexts(h,phase):
    # h: (...,HISTORY,2), chronological, ending just before new event.
    prev=np.concatenate([h[...,:1,:],h[...,:-1,:]],axis=-2)
    rel=relation(prev,h)
    short=rel[...,-4:,:].reshape(*rel.shape[:-2],4*D)
    long=rel.reshape(*rel.shape[:-2],HISTORY*D)
    ph=np.asarray(phase,dtype=np.float32)
    return short,long,ph
class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(4*D+D+3,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,48),nn.GELU())
        self.out=nn.Linear(48,1)
    def forward(self,short,long,ph,target):
        h=self.net(torch.cat([short,ph,target],-1))
        return self.out(h).squeeze(-1),h
class ContextLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(HISTORY*D+48+3,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,long,ph,core_h):
        # Bounded residual: the foundational relation remains present.
        return .8*torch.tanh(self.net(torch.cat([long,ph,core_h],-1)).squeeze(-1))
def evaluate_scores(core,upper,s,l,p,target):
    q,h=core(s,l,p,target)
    return q if upper is None else q+upper(l,p,h)
def examples_pair(x,beat,phrase,name):
    # x is a real, persistent notated voice pair, not maximum/minimum of a chord.
    # Only actual changes are sampled; preserve simultaneous moves and rests.
    out=[]
    for t in range(HISTORY,len(x)):
        if not (x[t]>0).all() or not (x[t-1]>0).all():continue
        if np.array_equal(x[t],x[t-1]):continue
        h=x[t-HISTORY:t].copy()
        p=np.array([beat[t],float(beat[t]==0),phrase[t]],np.float32)
        actual=x[t].copy()
        # Negatives are candidate transitions from real pitch neighbourhoods.
        # Match changed-voice mask to avoid a hold/change shortcut.
        options=[]
        for j in (0,1):
            if actual[j]==x[t-1,j]:continue
            for off in (-4,-2,-1,1,2,4):
                q=actual.copy();q[j]+=off
                if 1<=q[j]<=128 and q[j]!=x[t-1,j]:options.append(q)
        if not options:continue
        out.append((h,p,actual,np.array(options),name))
    return out
def bach():
    data,failed=extract();tr,va=split(data)
    def collect(works):
        result=[]
        for name,mid,mode,ps in works:
            for p in ps:
                x=p["x"].astype(np.int16)+1;t=np.arange(len(x))
                # position in actual phrase; beat phase in quarter-note grid.
                beat=((p["phase"]+t)%RES)/RES;phase=t/max(1,len(t)-1)
                for i,j in combinations(range(4),2):
                    result.extend(examples_pair(x[:,[i,j]],beat,phase,name))
        return result
    a,b=collect(tr),collect(va)
    print("FOUNDATION",len(tr),len(va),len(a),len(b),"parse failures",len(failed),flush=True)
    return a,b
def strict_parts(root,name):
    folder=root/name/"annotations";raw=[]
    for f in sorted((folder/"note").glob("*.csv")):
        if PERC.search(f.stem):continue
        notes=[]
        for r in read(f):
            a=round(float(r["onset"])*RES);b=max(a+1,round(float(r["offset"])*RES));p=int(float(r["midi_number"]))+1
            if 1<=p<=128:notes.append((a,b,p))
        if notes:raw.append((f.stem,notes))
    if not raw:return []
    n=max(b for _,ns in raw for a,b,p in ns)
    voices=[]
    for name_,ns in raw:
        x=np.zeros(n,np.int16);ok=True
        for a,b,p in ns:
            a=max(0,a)
            # Exclude polyphonic/divisi tracks rather than extract top notes.
            if (x[a:b]>0).any():ok=False;break
            x[a:b]=p
        if ok and np.count_nonzero(x)>n*.12:voices.append((name_,x))
    # Pair order by median register, but keep the same notated part throughout.
    voices.sort(key=lambda q:np.median(q[1][q[1]>0]))
    beat=(np.arange(n)%RES)/RES;phrase=np.zeros(n,np.float32)
    for r in read(folder/"form/form_analysis.csv"):
        a=max(0,round(float(r["phrase onset"])*RES));b=min(n,round(float(r["phrase offset"])*RES))
        if b>a:phrase[a:b]=np.linspace(0,1,b-a)
    result=[]
    for (i,x),(j,y) in combinations(voices,2):
        both=(x>0)&(y>0)
        if both.sum()<64 or np.mean((x[both]-y[both])%12==0)>.85:continue
        items=examples_pair(np.stack([x,y],-1),beat,phrase,name)
        rr=random.Random(20261216+len(result));result.extend(rr.sample(items,min(160,len(items))))
    print("CONTEXT_CORPUS",name,"monophonic_parts",len(voices),"pairs",len(result),flush=True)
    return result
def symphonic(data):
    root=s3_checkout(data/"s3");tr=[];va=[]
    # Hold entire movement out, including finale. Context layer uses real
    # notated monophonic instrument parts, not synthetic two-line reduction.
    for prefix in ("be","tc"):
        for i in range(1,5):
            name=prefix+str(i);items=strict_parts(root,name)
            (va if i==4 else tr).extend(items)
    return tr,va
def tensors(items,rng):
    h=np.stack([q[0] for q in items]);ph=np.stack([q[1] for q in items])
    pos=np.stack([q[2] for q in items]);neg=np.stack([rng.choice(q[3]) for q in items])
    s,l,p=contexts(h,ph)
    return tuple(torch.from_numpy(z) for z in (s,l,p,relation(h[:,-1],pos),relation(h[:,-1],neg)))
def epoch(core,upper,items,rng,opt=None,budget=10000):
    if not items:raise ValueError("empty relation corpus")
    if upper is None:core.train(opt is not None)
    else:core.eval();upper.train(opt is not None)
    # Deterministic validation subset; sampling bounded for CPU experiment.
    g=rng.sample(items,min(budget,len(items)));losses=0.;wins=0
    with torch.set_grad_enabled(opt is not None):
        for a in range(0,len(g),128):
            part=g[a:a+128];s,l,p,pos,neg=tensors(part,rng)
            v=evaluate_scores(core,upper,s,l,p,pos);z=evaluate_scores(core,upper,s,l,p,neg)
            delta=v-z;loss=F.softplus(-delta).mean()
            if opt:opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(upper.parameters() if upper is not None else core.parameters(),1);opt.step()
            losses+=float(loss.detach())*len(part);wins+=int((delta>0).sum())
    return dict(loss=losses/len(g),accuracy=wins/len(g),pairs=len(g))
def fit(core,upper,tr,va,replay,out,label):
    rng=random.Random(20261216);target=core if upper is None else upper
    opt=torch.optim.AdamW(target.parameters(),lr=.0008 if upper is None else .0005,weight_decay=.01)
    best=float("inf");state=None;report=[]
    for e in range(8):
        sample=rng.sample(tr,min(len(tr),12000))
        if replay:sample+=rng.sample(replay,min(len(replay),4000));rng.shuffle(sample)
        a=epoch(core,upper,sample,rng,opt,budget=len(sample))
        v=epoch(core,upper,va,random.Random(99),budget=6000)
        r=dict(epoch=e+1,train=a,validation=v);report.append(r)
        print("EPOCH",label,json.dumps(r),flush=True)
        if v["loss"]<best:best=v["loss"];state=copy.deepcopy(target.state_dict())
    target.load_state_dict(state);target.eval()
    torch.save(dict(state=state,kind=label,history=HISTORY,feature_dim=D),out/(label+".pt"))
    return report
def original_logits(logits,old,age,t,others,kind,guide=None,motif=None,end=None):
    # Exact prior scoring from accepted audition.choose, before sampling.
    scores=logits.detach().clone().float();strong=t%4==0
    lo,hi=(55,84) if kind=="lead" else (48,79)
    for p in range(CLASSES):
        if p and not lo<=p-1<=hi:scores[p]=-torch.inf;continue
        if p==0:
            if kind=="lead":scores[p]-=1.5
            elif old==0 and age>=12:scores[p]-=1.3
        else:
            scores[p]-=penalty(p,others,strong)
            if old and p!=old:scores[p]-=.15*max(0,abs(p-old)-4)+.24*max(0,abs(p-old)-9)
            if kind=="counter" and guide:
                if (p-guide)%12==0:scores[p]-=1.25
                if p>=guide:scores[p]-=.35
                if abs(p-guide)<=1:scores[p]-=.65
            if motif:scores[p]-=.40*abs(p-motif)
            if end and t%64>=56:scores[p]-=.10*abs(p-end)
        if p!=old and age<2 and t%16!=0:scores[p]-=2.0
        if p!=old and age<4 and t%4!=0:scores[p]-=.55
        if p==old and age>=12:scores[p]-=.10*(age-10)
    return scores
@torch.inference_mode()
def joint(model,core,upper,frames,attacks,style,seed):
    rng=torch.Generator().manual_seed(seed);y=np.zeros((N,2),np.int64)
    old=np.zeros(2,dtype=int);age=np.full(2,4);hidden=None;sty=torch.tensor([style]);shift=None
    fixed={0}
    for a,b in ((0,32),(32,64),(64,96),(96,128)):
        hits=np.flatnonzero(attacks[a:b,3])
        if len(hits):fixed.update(range(a+int(hits[-1]),b))
    # Only pairs involving the two new lines. The three original lower
    # parts retain the historical engine's exact output.
    pairs=[(i,j) for i,j in combinations(range(5),2) if j>=3]
    past=np.zeros((N+HISTORY,5),np.int64)
    relation_contributions=[]
    for t in range(N):
        prev=torch.tensor(old.copy()).view(1,1,2);ctx=context(frames,t)
        logits,_,hidden=model(prev,ctx,sty,prev[:,:,0],hidden)
        accom=frames[t,:3].tolist()
        motif=int(y[t-64,0])+shift if 64<=t<80 and y[t-64,0] and shift is not None else None
        l=original_logits(logits[0,0],int(old[0]),int(age[0]),t,accom,"lead",motif=motif,end=int(frames[(t//64+1)*64-1,3]))
        leads=[int(frames[t,3])] if t in fixed else l.topk(8).indices.tolist()
        candidates=[];prior=[]
        h=hidden[-1].view(1,1,-1)
        for lead in leads:
            co=model.counter(torch.cat([h,model.pitch(torch.tensor([[lead]]))],-1))[0,0]
            c=original_logits(co,int(old[1]),int(age[1]),t,accom+[lead],"counter",guide=lead,end=int(frames[(t//64+1)*64-1,1]))
            # Conditional normalization preserves relative generator priors.
            cp=c.log_softmax(-1);lp=l.log_softmax(-1)
            for counter in ([0] if t==N-1 else c.topk(8).indices.tolist()):
                candidates.append([lead,counter]);prior.append(float(cp[counter])+(0 if t in fixed else float(lp[lead])))
        # All candidate pairs are scored BEFORE choosing either new voice.
        # Core is invoked even in the contextual experiment; no bypass.
        states=np.array([accom+[c,l] for l,c in candidates],np.int64)
        hist=past[t:t+HISTORY]
        hh=np.stack([hist[:,[i,j]] for i,j in pairs])
        ph=np.tile(np.array([(t%RES)/RES,float(t%RES==0),(t%64)/63],np.float32),(len(pairs),1))
        ss,ll,pp=contexts(hh,ph)
        target=np.stack([relation(np.broadcast_to(hist[-1,[i,j]],(len(states),2)),states[:,[i,j]]) for i,j in pairs],1)
        def expand(z):return torch.from_numpy(np.broadcast_to(z,(len(states),)+z.shape).copy()).flatten(0,1)
        s,lx,p=expand(ss),expand(ll),expand(pp);tar=torch.from_numpy(target).flatten(0,1)
        val=(evaluate_scores(core,upper,s,lx,p,tar) if core is not None else torch.zeros(len(tar))).reshape(len(states),len(pairs))
        # Training task only saw active moving pairs. Score these, and
        # center per candidate; don't invent a rest penalty.
        oldpair=np.stack([hist[-1,[i,j]] for i,j in pairs])
        newpair=np.stack([states[:,[i,j]] for i,j in pairs],1)
        mask=torch.from_numpy((newpair>0).all(-1)&(oldpair>0).all(-1)[None,:]&(newpair!=oldpair[None,:,:]).any(-1))
        rel=(val*mask).sum(1)/mask.sum(1).clamp_min(1)
        rel=torch.where(mask.any(1),rel,torch.zeros_like(rel))
        # Bounded influence avoids overriding the already learned music.
        # Joint sampling retains variation; no rejection of full tracks.
        delta=(rel-rel.mean()).clamp(-1.5,1.5)
        q=torch.tensor(prior)+.85*delta
        idx=int(torch.multinomial((q/.85).softmax(0),1,generator=rng))
        lead,counter=candidates[idx];relation_contributions.append(float(delta[idx]))
        if t==64 and lead and y[0,0]:shift=lead-int(y[0,0])
        y[t]=[lead,counter];past[t+HISTORY]=accom+[counter,lead]
        age=np.where(y[t]==old,age+1,1);old=y[t].copy()
    return y,dict(mean_relation_adjustment=float(np.mean(relation_contributions)),scored_ticks=N)
def self_test():
    a=np.array([[49,65],[50,64]],np.int16)
    assert relation(a[:1],a[1:]).shape==(1,D)
    h=np.tile(a[0],(3,HISTORY,1));s,l,p=contexts(h,np.zeros((3,3),np.float32))
    m=Core();u=ContextLayer()
    q=evaluate_scores(m,u,*[torch.from_numpy(v) for v in (s,l,p,relation(h[:,-1],np.tile(a[1],(3,1))))])
    assert q.shape==(3,) and torch.isfinite(q).all()
    print("PASS: reusable pair relation, local core and contextual layer",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--lines",type=Path,required=True);p.add_argument("--historical",type=Path,required=True);p.add_argument("--accepted",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("framework-data"));p.add_argument("--out",type=Path,default=Path("framework-audition"))
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(20261216);self_test()
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("audio","midi"):(a.out/d).mkdir()
    tr,va=bach();core=Core();hist=fit(core,None,tr,va,None,a.out,"bach_core")
    before={k:v.clone() for k,v in core.state_dict().items()}
    core.requires_grad_(False);core.eval()
    base=epoch(core,None,va,random.Random(99),budget=6000)
    st,sv=symphonic(a.data);upper=ContextLayer()
    sym_base=epoch(core,None,sv,random.Random(99),budget=6000)
    h2=fit(core,upper,st,sv,tr,a.out,"symphonic_context")
    final=epoch(core,upper,va,random.Random(99),budget=6000)
    sym_final=epoch(core,upper,sv,random.Random(99),budget=6000)
    assert all(torch.equal(v,before[k]) for k,v in core.state_dict().items())
    report=dict(core_validation=base,context_foundation_validation=final,symphonic_before=sym_base,symphonic_after=sym_final,core_history=hist,context_history=h2)
    (a.out/"training.json").write_text(json.dumps(report,indent=2))
    print("FINAL VALIDATION",json.dumps({k:v for k,v in report.items() if "history" not in k}),flush=True)
    ck=torch.load(a.lines/"lines.pt",map_location="cpu",weights_only=False)
    model=Lines();model.load_state_dict(ck["state"]);model.eval();model.requires_grad_(False)
    original={k:v.clone() for k,v in model.state_dict().items()}
    catalog=json.loads((a.accepted/"catalog.json").read_text())["tracks"];tracks=[]
    for g,style,label,source in ((1,1,"beethoven9","beethoven"),(2,2,"tchaikovsky6","tchaikovsky"),(3,1,"beethoven9","beethoven")):
        orig=f"group{g:02d}_{label}_joint";row=next(r for r in catalog if r["id"]==orig);seed=int(row["seed"])
        ident=f"group{g:02d}_accepted14"
        for d,suffix in (("audio",".mp3"),("midi",".mid")):shutil.copy2(a.accepted/d/(orig+suffix),a.out/d/(ident+suffix))
        tracks.append(dict(row,id=ident,model="accepted14",pair=str(g),audio="audio/"+ident+".mp3",midi="midi/"+ident+".mid"))
        parts,f,attacks=load_base(a.historical/"midi"/f"group{g:02d}_{source}.mid")
        # Joint proposal without relation is a necessary ablation: compare
        # changed sampler itself, then its learned layers.
        for name,foundation,layer in (("joint_sampler",None,None),("bach_core",core,None),("symphonic_context",core,upper)):
            y,meta=joint(model,foundation,layer,f,attacks,style,seed)
            ident=f"group{g:02d}_{name}";s=stats(y,f);r=render(parts,y,"joint",ident,a.out)
            r.update(model=name,seed=seed,pair=str(g),metrics=s,framework=meta);tracks.append(r)
            print("VALID",ident,json.dumps(dict(metrics=s,framework=meta)),flush=True)
    assert all(torch.equal(v,original[k]) for k,v in model.state_dict().items())
    assert all(torch.equal(v,before[k]) for k,v in core.state_dict().items())
    assert len(tracks)==12
    payload=dict(version=1,batch="framework-20",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research only; source rights per earlier trials. See COMPOSER-TRIAL-20.md.\n")
    print("PASS: frozen original generator and frozen Bach framework, twelve unfiltered tracks",flush=True)
if __name__=="__main__":main()
