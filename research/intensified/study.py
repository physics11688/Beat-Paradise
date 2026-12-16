#!/usr/bin/env python3
"""Propulsion through cumulative sequential development of realized motifs."""
import argparse,copy,importlib.util,json,random,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("cumulative_parent",ROOT/"research/cumulative/study.py")
cu=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cu;spec.loader.exec_module(cu)
rf=cu.rf;tm=cu.tm;co=cu.co;na=cu.na;sd=cu.sd;met=cu.met;rec=cu.rec
from lines import s3_checkout,read,tick
from form_phrase import density

def sequences(root,arcs):
    result={1:[],2:[]}
    for style,items in arcs.items():
        seen=set()
        for q in items:
            key=(q["work"],q["parts"][-1])
            if key in seen:continue
            seen.add(key)
            f=root/q["work"]/"annotations/note"/(key[1]+".csv")
            ev=sorted((tick(r["onset"]),int(float(r["midi_number"]))) for r in read(f))
            for k in (3,4,5):
                for i in range(len(ev)-2*k+1):
                    z=ev[i:i+2*k];t=np.array([a for a,p in z]);p=np.array([p for a,p in z])
                    if np.any(np.diff(t)<=0) or t[-1]-t[0]>64:continue
                    x=np.diff(p[:k]);y=np.diff(p[k:])
                    err=float(np.mean(np.abs(x-y)))
                    if not x.any() or err>1.25:continue
                    step=int(p[k]-p[0])
                    if not 1<=step<=7:continue
                    ratio=float(np.median(np.diff(t[k:])/np.diff(t[:k])))
                    if not .4<=ratio<=1.25:continue
                    result[style].append(dict(work=key[0],part=key[1],events=k,step=step,ratio=ratio,interval_error=err))
    return result

def events(x,o,a,b,j=3):
    return [(t,int(x[t,j])) for t in range(a,b) if o[t,j] and x[t,j]>0]

def similarity(ref,got):
    n=min(len(ref),len(got))-1
    if n<=0:return None
    a=np.diff([p for t,p in ref]);b=np.diff([p for t,p in got])
    return float(np.mean(np.abs(a[:n]-b[:n])))

def schedule(a,b,ratio):
    # Boundaries on quarter-note grid, with progressively shorter units.
    # Do not insert a separate cadence at each unit.
    out=[];length=24
    while b-a>0:
        n=min(b-a,length)
        if b-a-n<4:n=b-a
        out.append((a,a+n));a+=n
        length=max(8,int(round(length*min(.86,ratio)/4))*4)
    return out

class IntensifiedMusic(cu.CumulativeMusic):
    def __init__(self,a,arcs,root):
        super().__init__(a,arcs,root)
        self.sequence_examples=sequences(root,arcs)
        print("MINED ASCENDING MOTIF SEQUENCES",{k:len(v) for k,v in self.sequence_examples.items()},flush=True)
    def compose(self,request):
        old=super().compose(request);base=old["cumulative"];seed=request["historical_seed"]+18701
        N=len(base.x);plan=copy.deepcopy(old["plan"]);cp=old["cadence"];hp=old["history"]
        cuts=[0]+np.cumsum([len(p["o"]) for p in plan]).tolist()
        keys=tm.tonal_context(hp,N);protected=set(hp["anchors"])
        end=int(cuts[-2]+cp["ticks"][0]);prefix=int(old["opening_ticks"])
        start=max(prefix,((end-80)//16)*16)
        assert prefix<=start<end<N
        rng=random.Random(seed)
        corpus=self.sequence_examples[request["style"]] or self.sequence_examples[1]+self.sequence_examples[2]
        if not corpus:raise ValueError("no empirical ascending sequence examples")
        # Use an observed transformation, preferably shorter temporal spacing.
        ranked=sorted(corpus,key=lambda q:(q["ratio"],q["interval_error"]))
        tr=rng.choice(ranked[:max(1,len(ranked)//3)])
        pool=events(base.x,base.o,max(0,start-48),start)
        if len(pool)<3:pool=events(base.x,base.o,0,start)
        assert len(pool)>=3
        k=min(tr["events"],len(pool))
        options=[pool[i:i+k] for i in range(len(pool)-k+1) if len(set(p for t,p in pool[i:i+k]))>1]
        motif=options[-1] if options else pool[-k:]
        original=list(motif)
        source=next(q for q in self.arcs[request["style"]] if q["work"]==old["source"]["work"] and q["span"]==old["source"]["span"])
        _,bach=self.grammar.sample(seed);arc=sd.adapt(source["arc"],bach)
        intent=self.style_grammar.targets(arc,plan,hp,self.model.states)
        intent["contour"][:start]=base.x[:start,:4]-1
        generated=base.x[:,:4].copy();attacks=base.o[:,:4].copy()
        assert np.array_equal(attacks,np.concatenate([p["o"] for p in plan]))
        links=na.motif_links(na.roles(self.root,source),cuts)
        states=self.model.states;ss=states.numpy()
        hi=float(np.percentile(ss[:,3],96))+1;lo=float(np.percentile(ss[:,3],5))+1
        units=schedule(start,end,float(tr["ratio"]));reports=[]
        self.intent=intent
        for ui,(a,b) in enumerate(units+[(end,N)]):
            closing=a==end
            previous=list(motif)
            n=b-a
            recent=events(generated,attacks,max(0,a-32),a)
            last=recent[-1][1] if recent else previous[-1][1]
            # Maintain a recognizable interval skeleton, then shift and
            # shorten its spacing. Each new seed comes from the actual
            # preceding realization, not a fresh corpus excerpt.
            pp=np.array([p for t,p in previous],float)
            d=np.diff([t for t,p in previous]);d=np.maximum(d,1)
            ratio=min(1.,max(.5,float(tr["ratio"])))
            span=max(1,float(d.sum()+np.median(d)))
            positions=np.rint(np.r_[0,np.cumsum(d)]*min(ratio,(n-1)/span)).astype(int)
            positions=np.maximum.accumulate(positions)
            # Guarantee strictly ordered legal slots when the unit is short.
            slots=[]
            for t in positions:
                z=int(t) if not slots else max(int(t),slots[-1]+1)
                if z>=n:break
                slots.append(z)
            pp=pp[:len(slots)]
            target={}
            if not closing and len(pp):
                shift=min(float(tr["step"]),max(1.,hi-pp.max()))
                root=min(hi,max(lo,pp[0]+shift))
                wanted=np.clip(root+pp-pp[0],lo,hi)
                for t,p in zip(slots,wanted):
                    g=a+t
                    j=max(i for i in range(len(cuts)-1) if cuts[i]<=g)
                    if g>=cuts[j]+plan[j]["arrival"]:continue
                    target[g]=int(round(p))
                    if g not in protected:attacks[g,3]=True
                if target:
                    # Carry the short motive contour through the entire
                    # unit, with the inherited harmonic targets untouched.
                    ts=sorted(target);v=np.interp(np.arange(a,b),ts,[target[t]-1 for t in ts])
                    intent["contour"][a:b,3]=.35*intent["contour"][a:b,3]+.65*v
            for i,p in enumerate(plan):
                p["o"]=attacks[cuts[i]:cuts[i+1]].copy();p["density"]=density(p["o"])
            assert all(attacks[t].all() for t in protected)
            # Reuse the learned contextual refiner on the newest realized
            # figure and the actual local harmony (not on random new notes).
            length=min(a,max(8,min(32,n)))
            prv=generated[a-length:a];po=attacks[a-length:a]
            center=np.mean(intent["contour"][a:b]+1,axis=0)
            z,m=cu.transformed_seed(prv,po,n,center,1/ratio,np.ones(4),2)
            if target:
                ts=sorted(target);z[:,3]=np.rint(np.interp(np.arange(a,b),ts,[target[t] for t in ts])).astype(int)
                m[:,3]=0
                for t in ts:m[t-a,3]=1
            ks=[tm.scale(k) for k in keys[a:b]]
            xx,ff=rf.features(prv,po,z,m,np.array([k[0] for k in ks]),np.array([k[1] for k in ks]),a%16,cu.chord_features(hp,a,b),2)
            with torch.inference_mode():
                p,_=self.refiner(torch.from_numpy(xx)[None],torch.from_numpy(ff)[None])
                logits=p[0].log_softmax(-1).numpy()
            orig_context=self.model.context;orig_scores=self.model.scores;at=[-1];hits=[0,0]
            def context(*args,**kw):
                at[0]+=1;return orig_context(*args,**kw)
            def scores(h,prev,mask,initial):
                z,p=orig_scores(h,prev,mask,initial);t=at[0]
                if t<a:
                    ok=(states==torch.as_tensor(generated[t]-1)).all(1)
                    assert ok.any();z=z.masked_fill(~ok[None],-torch.inf)
                else:
                    root,minor=tm.scale(keys[t]);phase=0 if t%16==0 else 1 if t%4==0 else 2
                    for j in range(4):
                        if not int(mask[0])&(1<<j):continue
                        if t<b:z=z+.65*torch.from_numpy(logits[t-a,j])[states[:,j]+1][None]
                        if prev[0,j]>=0:
                            u=(int(prev[0,j])-root)%12;v=(states[:,j]-root).remainder(12)
                            z=z+.45*torch.from_numpy(self.key_motion[int(minor),j,phase,u])[v][None]*(states[:,j]>=0)
                    if t in target:
                        # Strong motif identity, still subordinate to
                        # hard harmonic/hold/cadential legality.
                        err=(states[:,3]+1-target[t]).abs().float()
                        z=z-1.8*err[None];hits[1]+=1
                    hits[0]+=int(t<b)
                return z,p
            with patch.object(self.model,"context",side_effect=context),patch.object(self.model,"scores",side_effect=scores):
                x,o,calls,_=na.guided_story(self.style_grammar,self.model,self.harm,plan,cp,hp,intent,seed+ui*173,links)
            assert np.array_equal(x[:a]+1,generated[:a]) and np.array_equal(o,attacks)
            generated[a:b]=x[a:b]+1
            realized=[(t,int(generated[t,3])) for t in sorted(target) if generated[t,3]>0 and attacks[t,3]]
            all_events=events(generated,attacks,a,b)
            if not closing:
                # Feed back actual transformed anchor events, not intended notes.
                if len(realized)>=2:motif=realized
                elif len(all_events)>=2:motif=all_events[-min(k,len(all_events)):]
            reports.append(dict(start=a,end=b,closing=closing,input_motif=previous,planned=sorted(target.items()),
                realized=realized,all_lead_attacks=len(all_events),actual_calls=hits[0],motif_calls=hits[1],
                interval_error=similarity(previous,realized),lead_mean=float(generated[a:b,3].mean()-1)))
        assert np.array_equal(generated[:start],base.x[:start,:4])
        assert np.all((generated[1:]==generated[:-1])|attacks[1:])
        r=dict(old,plan=plan,cadence=cp,history=hp,o=attacks,mid=0,mode=0)
        pool=[]
        for i in range(3):
            q=self.event_proposal(r,rec.Fragment(generated.copy(),attacks.copy(),()),request["line_seed"]+i*137)
            q.x[:start,4]=base.x[:start,4];q.o[:start,4]=base.o[:start,4]
            if q.x[start,4]!=q.x[start-1,4]:q.o[start,4]=True
            na.validate(r,q);pool.append(q)
        f=met.timeline(N,0,cuts);log=[]
        top=self.build_metric(pool,0,N,pool[0],f,cuts,log);q=max(top,key=lambda z:z.score)
        self.intent=None
        assert np.array_equal(q.x[:start],base.x[:start]) and np.array_equal(q.o[:start],base.o[:start])
        r.update(intensified=q,reference=base,intensified_contract=na.validate(r,q),
                 propulsion=dict(start=start,cadence_start=end,original_motif=original,transform=tr,units=reports),
                 recursive_nodes=len(log))
        return r

def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical","recursive-time","directed","symphonic","narrative","contrast","tonal","refinement","cumulative"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("intensified-audition"))
    p.add_argument("--data",type=Path,default=Path("intensified-data"))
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
    model=IntensifiedMusic(a,arcs,root)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal","time_tree","refiner")}
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_previous";row=na.render(r["reference"],ident,a.out)
        assert met.notes(pm.PrettyMIDI(str(a.out/row["midi"])))==met.notes(pm.PrettyMIDI(str(a.cumulative/"midi"/f"group{g:02d}_cumulative.mid")))
        row.update(model="previous",pair=str(g));tracks.append(row)
        q=r["intensified"];ident=f"group{g:02d}_intensified";row=na.render(q,ident,a.out);row.update(model="intensified",pair=str(g));tracks.append(row)
        report=dict(group=g,propulsion=r["propulsion"],recursive_nodes=r["recursive_nodes"],changed_ticks=(q.x!=r["reference"].x).sum(0).tolist(),contract=r["intensified_contract"],before=co.stats(r["reference"]),after=co.stats(q))
        reports.append(report);print("PROPULSION RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    (a.out/"catalog.json").write_text(json.dumps(dict(version=1,batch="intensified",tracks=tracks,research_only=True),indent=2))
    print("PASS: cumulative parent reproduced, causal sequential motif development, unchanged build-up prefix and final cadence",flush=True)
if __name__=="__main__":main()
