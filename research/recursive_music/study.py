#!/usr/bin/env python3
"""Recursive composition by combining inherited score fragments.

Every node evaluates all voice trajectories, simultaneous relations, and
the boundary between its children. The original parent is an available
candidate, not a replaced decoder. Learned scores are research proxies.
"""
import argparse, copy, json, math, random, shutil, sys
from pathlib import Path
from dataclasses import dataclass
from itertools import combinations
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research/inheritance"))
from study import SymphonicMusic,historical,symphonic,make_midi,lookup,notes
from form_phrase import cadence_stats,form_stats
from phrase_lm import signature
from lines import s3_checkout,read,PERC,tick

# Shared learned encoders: transposition-relative features, persistent
# note attacks, real elapsed duration, and motion. No highest-note extraction.
def representation(x,o):
    x=np.asarray(x);o=np.asarray(o);n,k=x.shape
    sound=x>0;prev=np.concatenate([x[:1],x[:-1]])
    valid=sound&(prev>0);d=np.where(valid,np.clip(x-prev,-24,24)/24,0)
    age=np.zeros_like(x,dtype=np.float32);last=np.zeros(k,np.int64)
    rel=np.zeros_like(age)
    for t in range(n):
        if t:age[t]=np.where(o[t]|(x[t]!=x[t-1]),0,age[t-1]+1)
        rel[t]=np.where((last>0)&sound[t],np.clip(x[t]-last,-24,24)/24,0)
        last=np.where(sound[t],x[t],last)
    v=np.stack([sound,o,d,rel,np.minimum(age,32)/32,x/128,
                np.broadcast_to((np.arange(n)%4/4)[:,None],x.shape)],-1).astype(np.float32)
    i,j=np.array(list(combinations(range(k),2))).T
    both=sound[:,i]&sound[:,j];iv=np.where(both,x[:,j]-x[:,i],0)
    pc=np.where(both,iv%12,12)
    p=np.concatenate([np.eye(13,dtype=np.float32)[pc],np.clip(iv,-48,48)[...,None]/48,
                      d[:,i,None],d[:,j,None],o[:,i,None],o[:,j,None],both[...,None]],-1).astype(np.float32)
    return v.transpose(1,0,2),p.transpose(1,0,2)
class RelationTree(nn.Module):
    def __init__(self):
        super().__init__()
        self.voice=nn.GRU(7,24,batch_first=True)
        self.pair=nn.GRU(19,24,batch_first=True)
        self.horizontal=nn.Linear(24,1)
        self.vertical=nn.Linear(24,1)
        self.leaf=nn.Sequential(nn.Linear(48,48),nn.Tanh())
        self.join=nn.Sequential(nn.Linear(48*3,64),nn.GELU(),nn.Linear(64,48),nn.Tanh())
        self.total=nn.Linear(48,1)
    def local(self,v,p):
        B,K,T,_=v.shape;J=p.shape[1]
        a=self.voice(v.reshape(B*K,T,7))[1][-1].reshape(B,K,24)
        b=self.pair(p.reshape(B*J,T,19))[1][-1].reshape(B,J,24)
        # Mean and worst individual voice/pair are retained: a single bad
        # voice cannot disappear completely in an average over many voices.
        hs=self.horizontal(a).squeeze(-1);vs=self.vertical(b).squeeze(-1)
        h=.5*(hs.mean(1)+hs.min(1).values);z=.5*(vs.mean(1)+vs.min(1).values)
        return self.leaf(torch.cat([a.mean(1),b.mean(1)],-1)),h,z
    def forward(self,v,p):
        # A node is evaluated only after its children. Full local encoding
        # spans the child boundary; leaf scores remain in every ancestor.
        e,h,z=self.local(v,p);base=(h+z)*.5
        T=v.shape[2]
        if T<=8:return e,base+self.total(e).squeeze(-1)
        m=T//2
        le,l=self(v[:,:,:m],p[:,:,:m]);re,r=self(v[:,:,m:],p[:,:,m:])
        e=self.join(torch.cat([le,re,e],-1))
        return e,base+self.total(e).squeeze(-1)+.5*(l+r)

def collect(works):
    out=[]
    for name,mid,mode,ps in works:
        if mid!=0:continue
        for j in range(len(ps)):
            chosen=[]
            for p in ps[j:j+4]:
                if chosen and chosen[-1]["start"]+len(chosen[-1]["x"])!=p["start"]:break
                chosen.append(p)
            x=np.concatenate([q["x"] for q in chosen])+1
            o=np.concatenate([q["o"] for q in chosen])
            for n in (8,16,32,64,128):
                for a in range(0,len(x)-n+1,n):
                    if np.mean(x[a:a+n]>0)>.8 and o[a:a+n].sum()>=4:
                        out.append((x[a:a+n].copy(),o[a:a+n].copy(),name))
    return out
def orchestra(root,name):
    folder=root/name/"annotations";raw=[]
    for f in sorted((folder/"note").glob("*.csv")):
        if PERC.search(f.stem):continue
        seq=[]
        for r in read(f):
            a=max(0,tick(r["onset"]));b=max(a+1,tick(r["offset"]));p=int(float(r["midi_number"]))+1
            if 1<=p<=128:seq.append((a,b,p))
        if seq:raw.append(seq)
    if not raw:return []
    n=max(b for seq in raw for a,b,p in seq);voices=[]
    for seq in raw:
        x=np.zeros(n,np.int16);o=np.zeros(n,bool);ok=True
        for a,b,p in seq:
            if x[a:b].any():ok=False;break
            x[a:b]=p;o[a]=True
        if ok and np.count_nonzero(x)>.1*n:voices.append((x,o))
    if len(voices)<4:return []
    down=sorted({max(0,tick(r["onset"])) for r in read(folder/"temporal_attributes/downbeat.csv")})
    rng=random.Random(20261216);out=[]
    # Four or five persistent tracks, selected once per excerpt, not per note.
    for a,b in zip(down,down[1:]):
        if b-a!=16:continue
        for size in (16,32,64,128):
            if a+size>n or not all(a+i in down for i in range(0,size+1,16)):continue
            pool=[(x,o) for x,o in voices if np.mean(x[a:a+size]>0)>.65 and o[a:a+size].sum()>=3]
            if len(pool)<4:continue
            group=rng.sample(pool,min(5,len(pool)));group.sort(key=lambda z:np.median(z[0][z[0]>0]))
            x=np.stack([v[0][a:a+size] for v in group],1);o=np.stack([v[1][a:a+size] for v in group],1)
            if any(np.mean(x[:,i]==x[:,j])>.9 for i,j in combinations(range(x.shape[1]),2)):continue
            out.append((x,o,name))
    print("CORPUS",name,"voices",len(voices),"nodes",len(out),flush=True)
    return rng.sample(out,min(450,len(out)))
def corrupt(x,o,rng):
    a=x.copy();b=o.copy();n,k=a.shape;j=rng.randrange(k)
    kind=rng.randrange(3)
    if kind==0:
        # Disrupt one voice's timing while retaining its pitch vocabulary.
        s=rng.randrange(1,n);a[:,j]=np.roll(a[:,j],s);b[:,j]=np.roll(b[:,j],s)
    elif kind==1:
        # Swap neighboring smaller fragments of one persistent voice.
        m=n//2;a[:,j]=np.r_[a[m:,j],a[:m,j]];b[:,j]=np.r_[b[m:,j],b[:m,j]]
    else:
        # Disrupt local melodic continuation at an actual attack.
        on=np.flatnonzero(b[:,j]&(a[:,j]>0))
        t=int(rng.choice(on)) if len(on) else n//2
        end=t+1
        while end<n and not b[end,j] and a[end,j]==a[t,j]:end+=1
        if a[t,j]>0:a[t:end,j]=np.clip(a[t:end,j]+rng.choice([-5,-3,-2,2,3,5]),1,128)
    return a,b
def batch(items,rng,train,budget):
    groups={}
    order=rng.sample(items,min(budget,len(items)))
    for x,o,w in order:groups.setdefault(x.shape,[]).append((x,o))
    for key,g in groups.items():
        for i in range(0,len(g),24):
            vals=g[i:i+24];pos=[representation(x,o) for x,o in vals];neg=[representation(*corrupt(x,o,rng)) for x,o in vals]
            yield [torch.tensor(np.stack([z[j] for z in pos])) for j in range(2)],[torch.tensor(np.stack([z[j] for z in neg])) for j in range(2)]
def epoch(m,tr,rng,opt=None,budget=1800):
    m.train(opt is not None);s=0.;n=0;wins=0
    with torch.set_grad_enabled(opt is not None):
        for a,b in batch(tr,rng,opt is not None,budget):
            _,p=m(*a);_,q=m(*b);delta=p-q;loss=F.softplus(-delta).mean()
            if opt:opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            s+=float(loss.detach())*len(delta);n+=len(delta);wins+=int((delta>0).sum())
    return dict(n=n,loss=s/max(1,n),accuracy=wins/max(1,n))
def fit(m,tr,va,out):
    rng=random.Random(20261216);opt=torch.optim.AdamW(m.parameters(),lr=.001)
    best=float("inf");state=None;hist=[]
    for i in range(8):
        a=epoch(m,tr,rng,opt);b=epoch(m,va,random.Random(17),budget=600)
        hist.append(dict(epoch=i+1,train=a,validation=b));print("TREE EPOCH",json.dumps(hist[-1]),flush=True)
        if b["loss"]<best:best=b["loss"];state=copy.deepcopy(m.state_dict())
    m.load_state_dict(state);m.eval();m.requires_grad_(False)
    torch.save(dict(state=state,leaf_ticks=8),out/"recursive_relation.pt")
    (out/"training.json").write_text(json.dumps(hist,indent=2))
@dataclass
class Fragment:
    x: np.ndarray
    o: np.ndarray
    origins: tuple
    score: float=0.
@torch.inference_mode()
def evaluate(m,items):
    f=[representation(q.x,q.o) for q in items]
    _,s=m(*[torch.from_numpy(np.stack([z[j] for z in f])) for j in range(2)])
    for q,v in zip(items,s.tolist()):q.score=v
    return items
def legal_join(l,r):
    # All voice identities preserved; no pitch change without a real event.
    # Ties, same-pitch attacks and rests stay distinguishable.
    return bool(np.all((l.x[-1]==r.x[0])|r.o[0]))
def retain(m,items,base,width):
    # Keep the original parent fragment explicitly even if its learned
    # score is low. This guarantees a nonempty legal composition.
    uniq={}
    for q in items+[base]:uniq.setdefault((q.x.tobytes(),q.o.tobytes()),q)
    evaluated=evaluate(m,list(uniq.values()))
    scored=sorted(evaluated,key=lambda q:q.score,reverse=True)
    key=(base.x.tobytes(),base.o.tobytes())
    ref=uniq[key];top=scored[:width]
    if not any(q is ref for q in top):top.append(ref)
    return top
def build(m,pool,a,b,log,width=3):
    base=Fragment(pool[0].x[a:b].copy(),pool[0].o[a:b].copy(),((a,b,0),))
    if b-a<=8:
        items=[Fragment(q.x[a:b].copy(),q.o[a:b].copy(),((a,b,i),)) for i,q in enumerate(pool)]
        result=retain(m,items,base,width)
    else:
        mid=(a+b)//2
        L=build(m,pool,a,mid,log,width);R=build(m,pool,mid,b,log,width)
        items=[Fragment(np.concatenate([l.x,r.x]),np.concatenate([l.o,r.o]),l.origins+r.origins)
               for l in L for r in R if legal_join(l,r)]
        # All same-source fragments are also available, preventing a locally
        # discarded child from destroying a coherent inherited larger phrase.
        items += [Fragment(q.x[a:b].copy(),q.o[a:b].copy(),((a,b,i),)) for i,q in enumerate(pool)]
        result=retain(m,items,base,width)
    log.append(dict(start=a,end=b,candidates=len(items),retained=len(result),best=max(q.score for q in result),parent=base.score))
    return result
def assert_parent_contract(r,x,o):
    # Four inherited parts retain exactly the inherited rhythm plan and
    # every planned harmonic anchor; only legal alternatives can combine.
    a=x[:,:4]-1;on=o[:,:4]
    assert np.array_equal(on,r["o"])
    assert np.all((a[1:]==a[:-1])|on[1:])
    for t,anchor in r["history"]["anchors"].items():
        assert set(int(p)%12 for p in a[t] if p>=0)<=set(anchor["tones"])
        assert a[t,0]>=0
    cs=cadence_stats(a,on,r["plan"],r["cadence"]);fs=form_stats(a,on,r["mid"])
    assert cs["all_chords"] and cs["all_targets"] and fs["question_answer"]
    return dict(cadence=cs,form=fs)
class RecursiveMusic(SymphonicMusic):
    def __init__(self,paths):
        super().__init__(paths);self.tree=RelationTree()
    def proposal(self,r,x,o,seed):
        # Retain the old conditional line generator as an actual capability,
        # not just weights. Generate a fifth voice for the complete score
        # with one recurrent state, then recursively combine score fragments.
        y=symphonic.generate(self.lines,x+1,o,r["request"]["style"],seed,False)[:,1]
        aa=np.r_[True,y[1:]!=y[:-1]]
        return Fragment(np.column_stack([x+1,y]),np.column_stack([o,aa]),())
    def compose(self,request):
        r=super().compose(request)
        pool=[self.proposal(r,r["x"],r["o"],request["line_seed"])]
        # Same inherited plan, all harmonic anchors, and actual old decoder.
        # New proposals vary pitches in every original voice jointly.
        for i in range(1,6):
            x,o=historical.guided(self.model,self.harm,r["plan"],r["mid"],r["mode"],
                                  request["historical_seed"]+i*173,True,r["cadence"],True,r["history"])
            q=self.proposal(r,x,o,request["line_seed"]+i*137)
            assert_parent_contract(r,q.x,q.o);pool.append(q)
        log=[];top=build(self.tree,pool,0,len(pool[0].x),log)
        # Root candidates are already recursively constructed, not independent
        # whole-song rerolls. Output the strongest scored construction and the
        # unchanged parent; no minimum score or song rejection gate.
        chosen=max(top,key=lambda q:q.score)
        r["recursive"]=chosen;r["pool"]=pool;r["tree_log"]=log
        r["trace"]+=["RecursiveMusic:inherited_joint_proposals","RecursiveMusic:bottom_up_voice_pair_tree"]
        r["contract"]=assert_parent_contract(r,chosen.x,chosen.o)
        return r
def render(q,ident,out):
    # Preserve exact event boundaries for all five voices; no raster-only
    # merging of the four original voices.
    m=make_midi(q.x[:,:4]-1,q.o[:,:4]);parts=m.instruments
    for i,p in enumerate(parts):
        p.program=(42,48,48,73)[i]
        for note in p.notes:note.velocity=(64,53,53,84)[i]
    # Old helper already preserves fifth voice and checks accompaniment.
    y=np.stack([q.x[:,3],q.x[:,4]],1)
    return symphonic.render(parts,y,"counterline",ident,out)
def self_test():
    x=np.tile(np.array([[49,56,61,65,70]]),(16,1));o=np.zeros_like(x,bool);o[0]=True
    q=Fragment(x,o,());r=Fragment(x.copy(),o.copy(),());r.x[:,0]+=1
    assert not legal_join(q,r) or r.o[0,0]
    r.o[0,0]=False;assert not legal_join(q,r)
    m=RelationTree().eval();v,p=representation(x,o)
    assert v.shape==(5,16,7) and p.shape==(10,16,19)
    log=[];top=build(m,[q],0,16,log);assert np.array_equal(top[0].x,x) and len(log)==3
    print("PASS: recursive node assembly, all voices and pairs, legal sustain joins",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("recursive-audition"));p.add_argument("--data",type=Path,default=Path("recursive-data"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216);self_test()
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","midi","audio"):(a.out/d).mkdir()
    model=RecursiveMusic(a)
    tr=collect(model.train);va=collect(model.valid);print("BACH NODES",len(tr),len(va),flush=True)
    root=s3_checkout(a.data/"s3");st=[];sv=[]
    for pre in ("be","tc"):
        for i in range(1,5):(sv if i==4 else st).extend(orchestra(root,pre+str(i)))
    fit(model.tree,tr+st,va+sv,a.out)
    print("TREE VALIDATION",json.dumps(dict(bach=epoch(model.tree,va,random.Random(17),budget=600),symphonic=epoch(model.tree,sv,random.Random(17),budget=600) if sv else None)),flush=True)
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    before={k:v.clone() for k,v in model.model.state_dict().items()};old_lines={k:v.clone() for k,v in model.lines.state_dict().items()}
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=lookup(hc,hid);s=lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_accepted14"
        for d,suffix in (("audio",".mp3"),("midi",".mid")):shutil.copy2(a.accepted/d/(aid+suffix),a.out/d/(ident+suffix))
        tracks.append(dict(s,id=ident,model="accepted14",audio="audio/"+ident+".mp3",midi="midi/"+ident+".mid"))
        for name,q in (("parent_counter",r["pool"][0]),("recursive",r["recursive"])):
            ident=f"group{g:02d}_{name}";row=render(q,ident,a.out)
            row.update(model=name,seed=req["line_seed"],pair=str(g));tracks.append(row)
        q=r["recursive"];base=r["pool"][0]
        report=dict(group=g,tree=r["tree_log"],origins=q.origins,changed_ticks_per_voice=(q.x!=base.x).sum(0).tolist(),contract=r["contract"],trace=r["trace"])
        reports.append(report);print("TREE RESULT",json.dumps(report),flush=True)
    assert all(torch.equal(v,before[k]) for k,v in model.model.state_dict().items())
    assert all(torch.equal(v,old_lines[k]) for k,v in model.lines.state_dict().items())
    (a.out/"recursion.json").write_text(json.dumps(reports,indent=2))
    payload=dict(version=1,batch="recursive-harmony",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("PASS: inherited score generation, recursive fragments, all five voices, nine comparison tracks",flush=True)
if __name__=="__main__":main()
