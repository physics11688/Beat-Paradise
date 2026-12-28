#!/usr/bin/env python3
"""Polyphonic corruption/refinement pilot inspired by Yin-Yang and CAST.

The existing tonal/motivic composer remains the generator and joint
constraint engine. Learn an actual contextual note/rhythm refiner, not
another binary discriminator. Research only.
"""
import argparse,copy,importlib.util,json,random,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("tonal_parent",ROOT/"research/tonal_motivic/study.py")
tm=importlib.util.module_from_spec(spec);sys.modules[spec.name]=tm;spec.loader.exec_module(tm)
co=tm.co;na=tm.na;sd=tm.sd;met=tm.met;rec=tm.rec
from lines import s3_checkout
from form_phrase import density

def resize(x,n):
    return x[np.minimum(len(x)-1,np.floor(np.arange(n)*len(x)/n).astype(int))]
def shift(x,k):
    return np.where(x>0,np.clip(x+k,1,128),x)
def features(prev,px,x,o,root,minor,phase,chord,kind):
    n=len(x);t=np.arange(n)
    # Prior phrase resampled only as context, with explicit pitch and rhythm.
    a=resize(prev,n);b=resize(px,n)
    key=np.zeros((n,14),np.float32);key[np.arange(n),root]=1;key[:,12]=minor;key[:,13]=(t+phase)%16/16
    typ=np.eye(4,dtype=np.float32)[np.full(n,kind)]
    pos=np.stack([t/max(1,n-1),(t%4)/4],1)
    f=np.concatenate([o,b,key,chord,typ,pos],1).astype(np.float32)
    return np.concatenate([x,a],1).astype(np.int64),f

def examples(works):
    rows=[]
    for name,mid,mode,ps in works:
        if mid!=0:continue
        for p,q in zip(ps,ps[1:]):
            if p["start"]+len(p["x"])!=q["start"] or not 8<=len(q["x"])<=128:continue
            if len(p["x"])<4:continue
            rows.append((name,mode,p,q))
    return rows
def corrupt(x,o,rng,kind):
    a=x.copy();b=o.astype(np.float32).copy();n=len(a)
    if kind==0:
        # Mask contiguous spans, including rhythmic information.
        left=int(rng.integers(0,max(1,n-3)));right=min(n,left+int(rng.integers(4,17)))
        a[left:right]=129;b[left:right]=.5
    elif kind==1:
        # Perturb the whole event, not independent samples within a hold.
        for j in range(4):
            starts=np.unique(np.r_[0,np.flatnonzero(o[:,j]),n])
            for l,r in zip(starts,starts[1:]):
                if rng.random()<.35:a[l:r,j]=shift(a[l:r,j],int(rng.choice([-5,-3,-2,2,3,5])))
    elif kind==2:
        # Duration distortion / compressed or expanded material.
        k=float(rng.choice([.65,.8,1.25,1.5]))
        ix=np.minimum(n-1,np.floor(np.arange(n)*k).astype(int))
        a=a[ix];b=b[ix]
        b[1:]=np.maximum(b[1:],a[1:]!=a[:-1])
    else:
        # Partial motif fragments: hide selected voices / spans.
        j=int(rng.integers(0,4));a[:,j]=129;b[:,j]=.5
        l=int(rng.integers(0,n));a[l:,3]=129;b[l:,3]=.5
    return a,b

class PhraseRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.pitch=nn.Embedding(130,12)
        self.input=nn.Linear(8*12+40,96)
        self.body=nn.GRU(96,80,batch_first=True,bidirectional=True)
        self.note=nn.Linear(160,4*129);self.attack=nn.Linear(160,4)
    def forward(self,x,f):
        h,_=self.body(F.gelu(self.input(torch.cat([self.pitch(x).flatten(-2),f],-1))))
        return self.note(h).reshape(*h.shape[:2],4,129),self.attack(h)
def batches(rows,seed,train):
    rng=np.random.default_rng(seed);ids=np.arange(len(rows))
    if train:rng.shuffle(ids)
    for start in range(0,len(ids),24):
        group=[rows[int(i)] for i in ids[start:start+24]];n=max(len(q["x"]) for _,_,_,q in group);B=len(group)
        X=np.zeros((B,n,8),np.int64);H=np.zeros((B,n,40),np.float32)
        Y=np.full((B,n,4),-100,np.int64);O=np.zeros((B,n,4),np.float32);V=np.zeros((B,n,4),bool);C=V.copy()
        for i,(_,mode,p,q) in enumerate(group):
            k=int(rng.integers(-5,7)) if train else 0
            x=shift(q["x"]+1,k);o=q["o"];prev=shift(p["x"]+1,k)
            m=len(x);kind=int(rng.integers(0,4));z,b=corrupt(x,o,rng,kind)
            chord=np.zeros((m,12),np.float32)
            for t in range(0,m,4):
                # Explicit skeleton: actual sonority class at each beat.
                for v in x[t]:
                    if v>0:chord[t:min(m,t+4),(v-1)%12]=1
            xx,ff=features(prev,p["o"],z,b,np.full(m,k%12),np.full(m,mode),q["phase"],chord,kind)
            X[i,:m]=xx;H[i,:m]=ff;Y[i,:m]=x;O[i,:m]=o;V[i,:m]=True
            C[i,:m]=(z!=x)|(b!=o)
        yield tuple(torch.from_numpy(t) for t in (X,H,Y,O,V,C))
def epoch(model,rows,seed,opt=None):
    model.train(opt is not None);tot=np.zeros(5)
    for x,f,y,o,v,c in batches(rows,seed,opt is not None):
        with torch.set_grad_enabled(opt is not None):
            p,a=model(x,f);weight=1+2*c.float()
            ce=F.cross_entropy(p.reshape(-1,129),y.reshape(-1),ignore_index=-100,reduction="none").reshape_as(y)
            loss=(ce*weight*v).sum()/v.sum()+.6*(F.binary_cross_entropy_with_logits(a,o,reduction="none")*weight*v).sum()/v.sum()
            if opt:
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        mask=c&v
        tot += [float(loss.detach())*int(v.sum()),int(v.sum()),int(((p.argmax(-1)==y)&mask).sum()),int(((x[:,:,:4]==y)&mask).sum()),int(mask.sum())]
    return dict(loss=float(tot[0]/max(1,tot[1])),corrupted_pitch_accuracy=float(tot[2]/max(1,tot[4])),unchanged_input_accuracy=float(tot[3]/max(1,tot[4])),corrupted_frames=int(tot[4]))

def train_refiner(model,out):
    tr=examples(model.train);va=examples(model.valid)
    assert tr and va
    net=PhraseRefiner();opt=torch.optim.AdamW(net.parameters(),lr=.0015);hist=[];best=float("inf");ck=None
    for i in range(8):
        t=epoch(net,tr,20261216+i,opt);v=epoch(net,va,8841)
        hist.append(dict(epoch=i+1,train=t,validation=v));print("REFINER",json.dumps(hist[-1]),flush=True)
        if v["loss"]<best:best=v["loss"];ck=copy.deepcopy(net.state_dict())
    net.load_state_dict(ck);net.eval();net.requires_grad_(False)
    torch.save(dict(state=ck,architecture="bidirectional polyphonic corruption refiner"),out/"refiner.pt")
    (out/"training.json").write_text(json.dumps(dict(train_pairs=len(tr),valid_pairs=len(va),history=hist),indent=2))
    return net

def motif_transform(base,a,b,prefix,kind):
    n=b-a;motif=base.x[:prefix,:4];mo=base.o[:prefix,:4]
    # Use actual generated earlier material; map its duration and pitch
    # contour to the new phrase's register, not a corpus note sequence.
    if kind==0:
        lo=0;hi=max(4,min(prefix,16));z=resize(motif[lo:hi],n);o=resize(mo[lo:hi],n)
        # Partial seed: leave gaps for the refiner.
        z=z.copy();o=o.astype(np.float32);z[n//2:]=129;o[n//2:]=.5
    elif kind==1:
        z=resize(motif,n).copy();o=resize(mo,n).astype(np.float32)
        # Invert relative melodic direction of the lead, not the entire
        # vertical chord. Contextual reconstruction adapts the harmony.
        v=z[:,3];s=np.flatnonzero(v>0)
        if len(s):z[s,3]=np.clip(2*int(v[s[0]])-v[s],1,128)
    elif kind==2:
        ix=np.floor(np.arange(n)*prefix/max(1,n)*1.5).astype(int)%prefix
        z=motif[ix].copy();o=mo[ix].astype(np.float32)
    else:
        z=resize(motif,n).copy();o=resize(mo,n).astype(np.float32)
        z[:,1:3]=129;o[:,1:3]=.5
    for j in range(4):
        ids=np.flatnonzero((z[:,j]>0)&(z[:,j]<129));ref=base.x[a:b,j];ref=ref[ref>0]
        if len(ids) and len(ref):
            k=int(round(float(np.median(ref)-np.median(z[ids,j]))))
            z[ids,j]=shift(z[ids,j],k)
    return z,o

class RefinedMusic(tm.TonalMotivicMusic):
    def __init__(self,a,arcs,root):
        super().__init__(a,arcs,root)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8841);self.refiner=train_refiner(self,a.out)
    def compose(self,request):
        old=super().compose(request);base=old["tonal_score"];seed=request["historical_seed"]+11901
        plan=copy.deepcopy(old["plan"]);cp=old["cadence"];hp=old["history"]
        prefix=old["opening_ticks"];cuts=[0]+np.cumsum([len(p["o"]) for p in plan]).tolist()
        keys=tm.tonal_context(hp,len(base.x))
        source=next(q for q in self.arcs[request["style"]] if q["work"]==old["contrast_source"] and q["span"]==old["contrast_span"])
        _,bach=self.grammar.sample(seed);arc=sd.adapt(source["arc"],bach)
        intent=self.style_grammar.targets(arc,plan,hp,self.model.states)
        intent["contour"][:prefix]=base.x[:prefix,:4]-1
        # Same skeleton for all refinements. Preserve cadence and every
        # harmonic anchor, only permit rhythm changes away from them.
        pitch_logits=np.zeros((len(base.x),4,129),np.float32);rhythm=np.zeros((len(base.x),4),np.float32)
        kinds=[];protected=set(hp["anchors"])
        rng=random.Random(seed)
        with torch.inference_mode():
            for i in range(1,4):
                a,b=cuts[i:i+2];kind=rng.choice([0,1,2,3]);kinds.append(kind)
                x,o=motif_transform(base,a,b,prefix,kind)
                chroma=np.zeros((b-a,12),np.float32)
                for t in range(a,b):
                    if hp["active"][t] is not None:chroma[t-a,np.asarray(hp["active"][t],int)]=1
                ks=[tm.scale(k) for k in keys[a:b]]
                xx,ff=features(base.x[cuts[i-1]:a,:4],base.o[cuts[i-1]:a,:4],x,o,
                    np.array([k[0] for k in ks]),np.array([k[1] for k in ks]),a%16,chroma,kind)
                p,v=self.refiner(torch.from_numpy(xx)[None],torch.from_numpy(ff)[None])
                pitch_logits[a:b]=p[0].log_softmax(-1).numpy();rhythm[a:b]=v[0].sigmoid().numpy()
                # Keep the parent's rhythm except for well-supported
                # extra events or removal of reattacks of the same note.
                z=plan[i]["o"].copy()
                for t in range(1,plan[i]["arrival"]):
                    if a+t in protected or t%4==0 or z[t].all():continue
                    for j in range(4):
                        if rhythm[a+t,j]>.82:z[t,j]=True
                        elif rhythm[a+t,j]<.12 and base.x[a+t,j]==base.x[a+t-1,j]:z[t,j]=False
                plan[i]["o"]=z;plan[i]["density"]=density(z)
        attacks=np.concatenate([p["o"] for p in plan]);attacks[0]=True
        assert all(attacks[t].all() for t in protected)
        r=dict(old,plan=plan,cadence=cp,history=hp,o=attacks)
        self.intent=intent;pool=[];calls=[]
        links=na.motif_links(na.roles(self.root,source),cuts)
        for i in range(5):
            orig_context=self.model.context;orig_scores=self.model.scores;at=[-1];hits=[0,0]
            def context(*args,**kw):
                at[0]+=1;return orig_context(*args,**kw)
            def scores(h,prev,mask,initial):
                z,p=orig_scores(h,prev,mask,initial);t=at[0];states=self.model.states
                if t<prefix:
                    ok=(states==torch.as_tensor(base.x[t,:4]-1)).all(1)
                    assert ok.any();z=z.masked_fill(~ok[None],-torch.inf);hits[0]+=1
                else:
                    root,minor=tm.scale(keys[t]);phase=0 if t%16==0 else 1 if t%4==0 else 2
                    for j in range(4):
                        if not int(mask[0])&(1<<j):continue
                        # Learned refiner guides actual joint state sampling;
                        # all existing harmonic and hold constraints remain.
                        z=z+.6*torch.from_numpy(pitch_logits[t,j])[states[:,j]+1][None]
                        if prev[0,j]>=0:
                            a=(int(prev[0,j])-root)%12;b=(states[:,j]-root).remainder(12)
                            z=z+.45*torch.from_numpy(self.key_motion[int(minor),j,phase,a])[b][None]*(states[:,j]>=0)
                    hits[1]+=1
                return z,p
            with patch.object(self.model,"context",side_effect=context),patch.object(self.model,"scores",side_effect=scores):
                x,o,n,h=na.guided_story(self.style_grammar,self.model,self.harm,plan,cp,hp,intent,seed+i*173,links)
            assert np.array_equal(x[:prefix],base.x[:prefix,:4]-1)
            q=self.event_proposal(r,rec.Fragment(x+1,o,()),request["line_seed"]+i*137)
            q.x[:prefix,4]=base.x[:prefix,4];q.o[:prefix,4]=base.o[:prefix,4]
            if q.x[prefix,4]!=q.x[prefix-1,4]:q.o[prefix,4]=True
            na.validate(r,q);pool.append(q);calls.append(dict(decoder=n,refiner=hits[1],opening=hits[0],recurrence=h))
        f=met.timeline(len(base.x),0,cuts);log=[]
        top=self.build_metric(pool,0,len(base.x),pool[0],f,cuts,log)
        q=max(top,key=lambda z:z.score);self.intent=None
        assert np.array_equal(q.x[:prefix],base.x[:prefix]) and np.array_equal(q.o[:prefix],base.o[:prefix])
        r.update(refined=q,reference=base,refinement_contract=na.validate(r,q),refiner_calls=calls,
                 transforms=kinds,refinement_nodes=len(log),rhythm_changes=(q.o!=base.o).sum(0).tolist())
        return r
def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical","recursive-time","directed","symphonic","narrative","contrast","tonal"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("refinement-audition"))
    p.add_argument("--data",type=Path,default=Path("refinement-data"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","midi","audio"):(a.out/d).mkdir()
    root=s3_checkout(a.data/"s3");arcs={1:[],2:[]}
    for style,pre in ((1,"be"),(2,"tc")):
        for i in range(1,4):
            work=pre+str(i);arr=sd.load_arcs(root,work)
            if arr:
                f=co.orchestra_profile(root,work)
                for q in arr:q["whole_profile"]=co.sections(f,q["span"]).tolist()
            arcs[style].extend(arr)
    model=RefinedMusic(a,arcs,root)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal","time_tree","refiner")}
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_previous";row=na.render(r["reference"],ident,a.out)
        assert met.notes(pm.PrettyMIDI(str(a.out/row["midi"])))==met.notes(pm.PrettyMIDI(str(a.tonal/"midi"/f"group{g:02d}_tonal_motivic.mid")))
        row.update(model="previous",pair=str(g));tracks.append(row)
        q=r["refined"];ident=f"group{g:02d}_refined";row=na.render(q,ident,a.out);row.update(model="refined",pair=str(g));tracks.append(row)
        report=dict(group=g,opening_ticks=r["opening_ticks"],transforms=r["transforms"],calls=r["refiner_calls"],nodes=r["refinement_nodes"],
                    changed_ticks=(q.x!=r["reference"].x).sum(0).tolist(),rhythm_changes=r["rhythm_changes"],
                    contract=r["refinement_contract"],key_path=r["key_path"],before=co.stats(r["reference"]),after=co.stats(q))
        reports.append(report);print("REFINEMENT RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    (a.out/"catalog.json").write_text(json.dumps(dict(version=1,batch="refinement",tracks=tracks,research_only=True),indent=2))
    print("PASS: trained refiner, prior score reproduced, same opening, inherited harmonic skeleton and actual refined continuation",flush=True)
if __name__=="__main__":main()
