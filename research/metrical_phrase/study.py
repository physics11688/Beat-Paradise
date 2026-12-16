#!/usr/bin/env python3
"""Inherited recursive music + metrical and phrase-boundary context.
An experimental Bach-derived temporal relation, not an annotated
voice-specific phrase-boundary detector or a perceptual musicality score.
"""
import argparse, copy, importlib.util, json, random, shutil, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research/inheritance"))
from study import lookup,make_midi,notes,symphonic
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
rec=module("recursive_parent","research/recursive_music/study.py")
voice=module("continuous_parent","research/continuous_voice/study.py")
D=21
def timeline(n,phase,cuts):
    # Actual bar phase including pickup; distinguish four beats and all
    # subdivisions. Phrase positions are independent of meter.
    t=np.arange(n);bar=(t+phase)%16
    f=np.zeros((n,D),np.float32);f[np.arange(n),bar]=1
    for a,b in zip(cuts,cuts[1:]):
        f[a:b,16]=np.arange(b-a)/max(1,b-a-1)
        f[a:b,17]=np.minimum(32,np.arange(b-a))/32
        f[a:b,18]=np.minimum(32,b-np.arange(a,b))/32
        f[a,19]=1;f[b-1,20]=1
    return f
def samples(works):
    out=[]
    for name,mid,mode,ps in works:
        if mid!=0:continue
        for i in range(len(ps)-1):
            a,b=ps[i:i+2]
            if a["start"]+len(a["x"])!=b["start"]:continue
            x=np.concatenate([a["x"],b["x"]])+1
            o=np.concatenate([a["o"],b["o"]]);cut=len(a["x"]);n=len(x)
            f=timeline(n,a["phase"],[0,cut,n])
            # Context spans the real phrase boundary, rather than forcing a
            # new hidden state at the boundary. Retain longer joins as well.
            for rad in (16,32):
                l=max(0,cut-rad);r=min(n,cut+rad)
                if cut-l>=8 and r-cut>=8:
                    out.append((x[l:r],o[l:r],f[l:r],cut-l,name))
    return out
class TemporalRelation(nn.Module):
    def __init__(self):
        super().__init__()
        self.voice=nn.GRU(7+D,32,batch_first=True,bidirectional=True)
        self.pair=nn.GRU(19+D,24,batch_first=True,bidirectional=True)
        self.meter=nn.Sequential(nn.Linear(64+48,48),nn.GELU(),nn.Linear(48,1))
        self.join=nn.Sequential(nn.Linear(64+48,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,v,p,f):
        B,K,T,_=v.shape;J=p.shape[1]
        a=self.voice(torch.cat([v,f[:,None].expand(-1,K,-1,-1)],-1).reshape(B*K,T,-1))[1]
        b=self.pair(torch.cat([p,f[:,None].expand(-1,J,-1,-1)],-1).reshape(B*J,T,-1))[1]
        a=a.transpose(0,1).reshape(B,K,64);b=b.transpose(0,1).reshape(B,J,48)
        h=torch.cat([a.mean(1),b.mean(1)],-1)
        return self.meter(h).squeeze(-1),self.join(h).squeeze(-1)
def tensor(items):
    a=[rec.representation(x,o) for x,o,f,c,w in items]
    return (torch.tensor(np.stack([z[0] for z in a])),torch.tensor(np.stack([z[1] for z in a])),
            torch.tensor(np.stack([q[2] for q in items])))
def epoch(m,items,rng,opt=None,budget=2000):
    if not items:raise ValueError("no contiguous phrases")
    m.train(opt is not None);groups={}
    for q in rng.sample(items,min(budget,len(items))):groups.setdefault(len(q[0]),[]).append(q)
    n=0;losses=0.;ma=ja=0
    with torch.set_grad_enabled(opt is not None):
        for g in groups.values():
            for i in range(0,len(g),24):
                q=g[i:i+24];shift=[];broken=[]
                for x,o,f,c,w in q:
                    # Identical notes, wrong bar position: isolates the
                    # relationship between rhythm and metrical hierarchy.
                    bad=f.copy();bad[:,:16]=np.roll(bad[:,:16],rng.choice([2,4,6,8,10,12,14]),axis=1)
                    shift.append((x,o,bad,c,w))
                    # Preserve note/rest content, shift a single voice in
                    # the successor phrase. No invented overlap labels.
                    a=x.copy();b=o.copy();j=rng.randrange(x.shape[1]);s=rng.randrange(1,len(x)-c)
                    a[c:,j]=np.roll(a[c:,j],s);b[c:,j]=np.roll(b[c:,j],s)
                    broken.append((a,b,f,c,w))
                u,v=m(*tensor(q));z,_=m(*tensor(shift));_,h=m(*tensor(broken))
                delta=u-z;cross=v-h
                loss=(F.softplus(-delta)+F.softplus(-cross)).mean()
                if opt:opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                n+=len(q);losses+=float(loss.detach())*len(q);ma+=int((delta>0).sum());ja+=int((cross>0).sum())
    return dict(n=n,loss=losses/n,meter_accuracy=ma/n,transition_accuracy=ja/n)
def fit(m,tr,va,out):
    opt=torch.optim.AdamW(m.parameters(),lr=.001);rng=random.Random(42);best=float("inf");state=None;hist=[]
    for e in range(12):
        a=epoch(m,tr,rng,opt);b=epoch(m,va,random.Random(21))
        hist.append(dict(epoch=e+1,train=a,validation=b));print("TEMPORAL EPOCH",json.dumps(hist[-1]),flush=True)
        if b["loss"]<best:best=b["loss"];state=copy.deepcopy(m.state_dict())
    m.load_state_dict(state);m.eval();m.requires_grad_(False)
    torch.save(dict(state=state,phase="actual 4/4 bar phase and adjacent annotated phrases"),out/"temporal.pt")
    (out/"training.json").write_text(json.dumps(hist,indent=2))
class MetricPhraseMusic(rec.RecursiveMusic):
    def __init__(self,a):
        super().__init__(a)
        self.tree.load_state_dict(torch.load(a.recursive/"recursive_relation.pt",map_location="cpu",weights_only=False)["state"])
        self.tree.eval();self.tree.requires_grad_(False)
        self.trajectory=voice.VoiceTrajectory()
        self.trajectory.load_state_dict(torch.load(a.continuous/"voice_trajectory.pt",map_location="cpu",weights_only=False)["state"])
        self.trajectory.eval();self.trajectory.requires_grad_(False)
        self.temporal=TemporalRelation()
    def event_proposal(self,r,q,seed):
        rr=dict(r,x=q.x[:,:4]-1,o=q.o[:,:4])
        ev=voice.ContinuousVoiceMusic.extend(self,rr,seed)
        x=np.zeros(len(q.x),np.int64);o=np.zeros(len(x),bool)
        for t,p,d in ev:x[t:t+d]=p;o[t]=True
        return rec.Fragment(np.column_stack([q.x[:,:4],x]),np.column_stack([q.o[:,:4],o]),())
    @torch.inference_mode()
    def rank(self,items,a,b,base,f,width=4):
        # The old recursive model still executes for every candidate.
        # Evaluate the new layer on overlapping context windows, carrying
        # both sides of every join, using the actual absolute metrical phase.
        uniq={}
        for q in items:uniq.setdefault((q.x.tobytes(),q.o.tobytes()),q)
        qs=list(uniq.values());rec.evaluate(self.tree,qs)
        lo=max(0,a-16);hi=min(len(base.x),b+16)
        windows=[]
        for q in qs:
            x=base.x[lo:hi].copy();o=base.o[lo:hi].copy()
            x[a-lo:b-lo]=q.x;o[a-lo:b-lo]=q.o
            windows.append((x,o,f[lo:hi],0,"candidate"))
        m,j=self.temporal(*tensor(windows))
        # Bounded addition keeps the inherited score active. No replacement.
        for q,d in zip(qs,(2*torch.tanh(m/2)+2*torch.tanh(j/2)).tolist()):q.score+=d
        top=sorted(qs,key=lambda q:q.score,reverse=True)[:width]
        return top
    def build_metric(self,pool,a,b,base,f,cuts,log):
        local=[rec.Fragment(q.x[a:b].copy(),q.o[a:b].copy(),((a,b,i),)) for i,q in enumerate(pool)]
        if b-a>8:
            # Split at actual parent phrase boundaries where present,
            # else actual bar or beat boundaries nearest the midpoint.
            options=[t for t in cuts if a+4<=t<=b-4]
            if not options:options=[t for t in range(a+4,b-3) if t%16==0]
            if not options:options=[t for t in range(a+4,b-3) if t%4==0]
            if options:
                mid=min(options,key=lambda t:abs(t-(a+b)/2))
                L=self.build_metric(pool,a,mid,base,f,cuts,log);R=self.build_metric(pool,mid,b,base,f,cuts,log)
                local += [rec.Fragment(np.concatenate([l.x,r.x]),np.concatenate([l.o,r.o]),l.origins+r.origins)
                          for l in L for r in R if rec.legal_join(l,r)]
        top=self.rank(local,a,b,base,f)
        # Retain original recursive fragment, even if new score is lower.
        q=local[0]
        if not any(np.array_equal(q.x,z.x) and np.array_equal(q.o,z.o) for z in top):top.append(q)
        log.append(dict(start=a,end=b,candidates=len(local),retained=len(top),score=max(z.score for z in top)))
        return top
    def compose(self,request):
        r=super().compose(request)
        base=r["recursive"];pool=[base]+r["pool"]
        # Integrate the previously learned persistent event voice without
        # removing original recursive candidates or changing four old voices.
        pool += [self.event_proposal(r,q,request["line_seed"]+i*137) for i,q in enumerate(pool[:4])]
        cuts=[0]+np.cumsum([len(p["o"]) for p in r["plan"]]).tolist()
        f=timeline(len(base.x),0,cuts);log=[]
        top=self.build_metric(pool,0,len(base.x),base,f,cuts,log)
        q=max(top,key=lambda z:z.score)
        r["metric"]=q;r["metric_log"]=log;r["metric_contract"]=rec.assert_parent_contract(r,q.x,q.o)
        return r
def render(q,ident,out):
    # All note boundaries preserved, including reattacks of the fifth voice.
    m=make_midi(q.x[:,:4]-1,q.o[:,:4])
    ev=voice.event_list(q.x[:,4],q.o[:,4])
    return voice.render_events(m.instruments,ev,ident,out)
def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("metrical-audition"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","audio","midi"):(a.out/d).mkdir()
    assert timeline(32,12,[0,16,32])[0,12]==1
    model=MetricPhraseMusic(a)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory")}
    tr=samples(model.train);va=samples(model.valid);print("PHRASE PAIRS",len(tr),len(va),flush=True)
    fit(model.temporal,tr,va,a.out)
    print("TEMPORAL VALIDATION",json.dumps(epoch(model.temporal,va,random.Random(21))),flush=True)
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=lookup(hc,hid);s=lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_recursive_previous"
        old=f"group{g:02d}_recursive"
        for d,suffix in (("audio",".mp3"),("midi",".mid")):shutil.copy2(a.recursive/d/(old+suffix),a.out/d/(ident+suffix))
        tracks.append(dict(id=ident,genre="previous recursive",model="recursive",audio="audio/"+ident+".mp3",midi="midi/"+ident+".mid",pair=str(g)))
        ident=f"group{g:02d}_metrical_phrase"
        row=render(r["metric"],ident,a.out);row.update(model="metrical_phrase",pair=str(g));tracks.append(row)
        report=dict(group=g,changed_ticks_per_voice=(r["metric"].x!=r["recursive"].x).sum(0).tolist(),contract=r["metric_contract"],nodes=r["metric_log"])
        reports.append(report);print("METRICAL RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    payload=dict(version=1,batch="metrical-phrase",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("PASS: frozen inherited layers, actual meter phase, overlapping phrase context, six comparison tracks",flush=True)
if __name__=="__main__":main()
