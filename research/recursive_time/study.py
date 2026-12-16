#!/usr/bin/env python3
"""Recursive time relationships: inherit, do not replace, the existing engine.
Learn how temporal relations compose over real beat/bar/phrase boundaries.
"""
import argparse, copy, importlib.util, json, random, shutil, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("metrical_parent",ROOT/"research/metrical_phrase/study.py")
met=importlib.util.module_from_spec(spec);sys.modules[spec.name]=met;spec.loader.exec_module(met)
rec=met.rec
D=met.D
def structure(f,a,b):
    """Actual metrical and annotated phrase boundaries, not an arbitrary binary cut."""
    if b-a<=4:return (a,b,None)
    ids=list(range(a+1,b))
    # Keep splits away from degenerate tiny children where possible.
    usable=[t for t in ids if a+2<=t<=b-2] or ids
    phase=f[:,:16].argmax(1)
    classes=([t for t in usable if f[t,19]>.5],
             [t for t in usable if phase[t]==0],
             [t for t in usable if phase[t]%4==0],usable)
    m=min(next(v for v in classes if v),key=lambda t:abs(t-(a+b)/2))
    return (a,b,m,structure(f,a,m),structure(f,m,b))
def measure(tree):
    if tree[2] is None:return (1,0)
    l=measure(tree[3]);r=measure(tree[4])
    return (1+l[0]+r[0],1+l[1]+r[1])
def spans(works):
    out=[]
    for name,mid,mode,ps in works:
        if mid!=0:continue
        for i in range(len(ps)-1):
            chosen=[];n=0
            for p in ps[i:i+4]:
                if chosen and chosen[-1]["start"]+len(chosen[-1]["x"])!=p["start"]:break
                if n+len(p["x"])>128:break
                chosen.append(p);n+=len(p["x"])
            if len(chosen)<2 or n<16:continue
            x=np.concatenate([p["x"] for p in chosen])+1
            o=np.concatenate([p["o"] for p in chosen])
            cuts=[0]+np.cumsum([len(p["x"]) for p in chosen]).tolist()
            f=met.timeline(n,chosen[0]["phase"],cuts)
            out.append((x,o,f,cuts[1:-1],name))
    return out
class TimeComposition(nn.Module):
    def __init__(self,old_tree,old_temporal):
        super().__init__()
        # Both are the actual earlier checkpoints. They remain fixed and are
        # used at EVERY node and EVERY boundary overlap, not only the root.
        self.old_tree=old_tree;self.old_temporal=old_temporal
        self.old_tree.requires_grad_(False);self.old_temporal.requires_grad_(False)
        self.local=nn.Sequential(nn.Linear(48+4+3*D+1,64),nn.GELU(),nn.Linear(64,48),nn.Tanh())
        self.merge=nn.Sequential(nn.Linear(192,96),nn.GELU(),nn.Linear(96,48),nn.Tanh())
        self.head=nn.Linear(48,2)
    def describe(self,v,p,f,a,b):
        # Frozen individual voice and pair encoders and original metrical
        # relation provide the inherited base representation.
        vv=v[:,:,a:b];pp=p[:,:,a:b];ff=f[:,a:b]
        with torch.no_grad():
            e,h,z=self.old_tree.local(vv,pp)
            m,j=self.old_temporal(vv,pp,ff)
        scale=torch.full((len(f),1),min(1.,np.log2(b-a)/7),device=f.device)
        return torch.cat([e,torch.stack([h,z,m,j],-1),ff[:,0],ff[:,-1],ff.mean(1),scale],-1)
    def encode(self,v,p,f,tree):
        a,b,m=tree[:3]
        own=self.describe(v,p,f,a,b)
        if m is None:return (own,)
        # Overlap includes the actual sounding and attacking voices both
        # before and after this join, at EVERY hierarchical scale.
        radius=max(2,min(16,(b-a)//4))
        lo=max(a,m-radius);hi=min(b,m+radius)
        boundary=self.describe(v,p,f,lo,hi)
        return own,boundary,self.encode(v,p,f,tree[3]),self.encode(v,p,f,tree[4])
    def forward(self,node):
        e=self.local(node[0]);s=self.head(e)
        if len(node)==1:return e,s
        l,ls=self(node[2]);r,rs=self(node[3]);over=self.local(node[1])
        h=self.merge(torch.cat([e,l,r,over],-1))
        # Child metric/phrase relationships are part of the parent score.
        # The join has its own learned representation and contribution.
        return h,self.head(h)+.5*s+.5*(ls+rs)+.25*self.head(over)
def inputs(items):
    vals=[rec.representation(x,o) for x,o,f in items]
    return [torch.from_numpy(np.stack([z[i] for z in vals])) for i in range(2)]+[torch.from_numpy(np.stack([z[2] for z in items]))]
def variants(q,rng):
    x,o,f,cuts,name=q
    bad=f.copy();bad[:,:16]=np.roll(bad[:,:16],rng.choice([2,4,6,8,10,12,14]),axis=1)
    a=x.copy();b=o.copy();j=rng.randrange(x.shape[1]);cut=rng.choice(cuts)
    # Preserve all actual note tokens and events, but disrupt the relative
    # timing of one voice around a real phrase join, not arbitrary chord noise.
    lo=max(0,cut-8);hi=min(len(x),cut+16);s=rng.randrange(1,hi-lo)
    a[lo:hi,j]=np.roll(a[lo:hi,j],s);b[lo:hi,j]=np.roll(b[lo:hi,j],s)
    return [(x,o,f),(x,o,bad),(a,b,f)]
@torch.no_grad()
def cache(model,items,seed,budget):
    rng=random.Random(seed);out=[]
    model.old_tree.eval();model.old_temporal.eval()
    for i,q in enumerate(rng.sample(items,min(budget,len(items)))):
        vv=variants(q,rng);f=q[2];tree=structure(f,0,len(f))
        # Same split topology for positive and both negatives: don't let
        # the classifier win solely from changed tree depth.
        out.append(model.encode(*inputs(vv),tree))
        if (i+1)%100==0:print("CACHE",seed,i+1,flush=True)
    return out
def epoch(model,data,opt=None):
    n=0;s=0.;m=j=0
    with torch.set_grad_enabled(opt is not None):
        for node in data:
            _,q=model(node)
            a=q[0,0]-q[1,0];b=q[0,1]-q[2,1]
            loss=F.softplus(-a)+F.softplus(-b)
            if opt:opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            n+=1;s+=float(loss.detach());m+=int(a>0);j+=int(b>0)
    return dict(n=n,loss=s/n,meter_accuracy=m/n,overlap_accuracy=j/n)
def fit(model,tr,va,out):
    if not tr or not va:raise ValueError("no adjacent phrase spans")
    train=cache(model,tr,23,300);valid=cache(model,va,91,150)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0007,weight_decay=.01);rng=random.Random(20261216);best=float("inf");state=None;hist=[]
    for e in range(8):
        rng.shuffle(train);a=epoch(model,train,opt);b=epoch(model,valid)
        hist.append(dict(epoch=e+1,train=a,validation=b));print("RECURSIVE TIME EPOCH",json.dumps(hist[-1]),flush=True)
        if b["loss"]<best:best=b["loss"];state=copy.deepcopy({k:v for k,v in model.state_dict().items() if not k.startswith(("old_tree.","old_temporal."))})
    missing,extra=model.load_state_dict(state,strict=False)
    assert not extra and all(k.startswith(("old_tree.","old_temporal.")) for k in missing)
    model.eval()
    torch.save(dict(state=state,architecture="beat/bar/phrase recursive relations"),out/"recursive_time.pt")
    (out/"training.json").write_text(json.dumps(hist,indent=2))
    print("RECURSIVE TIME VALIDATION",json.dumps(epoch(model,valid)),flush=True)
class RecursiveTimeMusic(met.MetricPhraseMusic):
    def __init__(self,a):
        super().__init__(a)
        self.temporal.load_state_dict(torch.load(a.metrical/"temporal.pt",map_location="cpu",weights_only=False)["state"])
        self.temporal.eval();self.temporal.requires_grad_(False)
        self.time_tree=TimeComposition(self.tree,self.temporal)
        self.use_recursive_time=True
        self.audit=[]
    @torch.inference_mode()
    def rank(self,items,a,b,base,f,width=4):
        if not self.use_recursive_time:return super().rank(items,a,b,base,f,width)
        # Preserve every inherited candidate and both prior scores.
        qs=super().rank(items,a,b,base,f,width=len(items))
        lo=max(0,a-16);hi=min(len(base.x),b+16);ff=f[lo:hi]
        windows=[]
        for q in qs:
            x=base.x[lo:hi].copy();o=base.o[lo:hi].copy()
            x[a-lo:b-lo]=q.x;o[a-lo:b-lo]=q.o
            windows.append((x,o,ff))
        tree=structure(ff,0,len(ff))
        # Bound the batch memory for the full hierarchy.
        ds=[]
        for i in range(0,len(windows),16):
            _,v=self.time_tree(self.time_tree.encode(*inputs(windows[i:i+16]),tree))
            ds.extend((1.25*torch.tanh(v/3).sum(-1)).tolist())
        for q,d in zip(qs,ds):q.score+=d
        nodes,overlaps=measure(tree)
        self.audit.append(dict(start=a,end=b,context=[lo,hi],candidates=len(qs),nodes_per_candidate=nodes,overlap_checks_per_candidate=overlaps))
        return sorted(qs,key=lambda q:q.score,reverse=True)[:width]
    def compose(self,request):
        self.audit=[]
        r=super().compose(request)
        r["recursive_time_log"]=copy.deepcopy(self.audit)
        r["trace"]+=["RecursiveTimeMusic:inherited_node_relations","RecursiveTimeMusic:recursive_child_and_overlap_composition"]
        return r
def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("recursive-time-audition"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","midi","audio"):(a.out/d).mkdir()
    f=met.timeline(32,12,[0,13,32]);t=structure(f,0,len(f));assert t[2]==13
    assert measure(t)[0]>1 and measure(t)[1]>0
    model=RecursiveTimeMusic(a)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal")}
    tr=spans(model.train);va=spans(model.valid);print("REAL PHRASE SPANS",len(tr),len(va),flush=True)
    fit(model.time_tree,tr,va,a.out)
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint"
        h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        # Exact previous result is the baseline. In addition to reproducing
        # its underlying parent model, compare disabled extension to previous
        # actual MIDI before evaluating the newly added recursive relation.
        model.use_recursive_time=False
        old=model.compose(req)
        ident=f"group{g:02d}_metrical_previous"
        original=f"group{g:02d}_metrical_phrase"
        row=met.render(old["metric"],ident,a.out)
        import pretty_midi as pm
        assert met.notes(pm.PrettyMIDI(str(a.out/row["midi"])))==met.notes(pm.PrettyMIDI(str(a.metrical/"midi"/(original+".mid"))))
        row.update(model="metrical_previous",pair=str(g));tracks.append(row)
        model.use_recursive_time=True
        r=model.compose(req)
        ident=f"group{g:02d}_recursive_time"
        row=met.render(r["metric"],ident,a.out);row.update(model="recursive_time",pair=str(g));tracks.append(row)
        audit=r["recursive_time_log"];assert audit and any(q["overlap_checks_per_candidate"]>0 for q in audit)
        report=dict(group=g,disabled_reproduces_parent=True,changed_ticks_per_voice=(r["metric"].x!=old["metric"].x).sum(0).tolist(),
                    inherited_contract=r["metric_contract"],recursive_nodes=sum(q["candidates"]*q["nodes_per_candidate"] for q in audit),
                    overlap_checks=sum(q["candidates"]*q["overlap_checks_per_candidate"] for q in audit),calls=audit)
        reports.append(report);print("RECURSIVE TIME RESULT",json.dumps({k:v for k,v in report.items() if k!="calls"}),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    payload=dict(version=1,batch="recursive-time",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("PASS: previous output reproduced, frozen ancestors, recursive meter and phrase overlaps",flush=True)
if __name__=="__main__":main()
