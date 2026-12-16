#!/usr/bin/env python3
"""Recursive, cumulative development of the actual generated music.
Empirical multi-scale score contours + the trained contextual refiner.
"""
import argparse,copy,importlib.util,json,random,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("refined_parent",ROOT/"research/refinement/study.py")
rf=importlib.util.module_from_spec(spec);sys.modules[spec.name]=rf;spec.loader.exec_module(rf)
tm=rf.tm;co=rf.co;na=rf.na;sd=rf.sd;met=rf.met;rec=rf.rec
from lines import s3_checkout
from form_phrase import density

def resample(z,n):
    z=np.asarray(z);q=np.linspace(0,len(z)-1,n)
    return np.stack([np.interp(q,np.arange(len(z)),v) for v in z.T],1)
def pyramid(profile,n):
    # Empirical coarse-to-fine decomposition. Local waves are measured
    # relative to their enclosing span, not prescribed identical arches.
    z=co.normalize(np.asarray(profile));raw=.55*z[:,0]+.30*z[:,1]+.15*z[:,2]
    levels=[];last=np.full(len(raw),raw.mean())
    for k in (2,4,8,16,32):
        u=np.empty(len(raw))
        for ix in np.array_split(np.arange(len(raw)),k):u[ix]=raw[ix].mean()
        levels.append(np.interp(np.linspace(0,len(raw)-1,n),np.arange(len(raw)),u-last))
        last=u
    return np.array(levels)
def source_rank(q):
    v=pyramid(q["whole_profile"],32).sum(0)
    w=np.array([a.mean() for a in np.array_split(v,8)])
    # Prefer genuine large-scale ascent followed by relief, with smaller
    # rises and falls. Scores are activity proxies, not perceptual labels.
    peak=int(np.argmax(w[1:7])+1)
    return float(w[peak]-w[:2].mean()+.8*(w[peak]-w[-1])+.35*np.abs(np.diff(w)).mean())
def chord_features(hp,a,b):
    c=np.zeros((b-a,12),np.float32)
    for t in range(a,b):
        if hp["active"][t] is not None:c[t-a,np.asarray(hp["active"][t],int)]=1
    return c
def transformed_seed(x,o,n,center,ratio,shape,kind):
    # Transform only music actually generated within this composition.
    # Duration compression/expansion derives from source activity ratios.
    k=np.clip(ratio,.65,1.8)
    ids=np.minimum(len(x)-1,(np.arange(n)*len(x)/n*k).astype(int)%len(x))
    z=x[ids].copy();m=o[ids].astype(np.float32).copy()
    for j in range(4):
        valid=np.flatnonzero(z[:,j]>0)
        if len(valid):
            v=z[valid,j].astype(float);med=np.median(v)
            # Register and contour variation learned from source score
            # windows. Keep the direction of the original musical figure.
            gain=float(np.clip(shape[j],.6,1.8))
            z[valid,j]=np.clip(np.rint(center[j]+gain*(v-med)),1,128).astype(int)
    if kind==0:
        z[n*3//4:]=129;m[n*3//4:]=.5
    elif kind==3:
        z[:,1:3]=129;m[:,1:3]=.5
    return z,m

class CumulativeMusic(rf.RefinedMusic):
    def __init__(self,a,arcs,root):
        super().__init__(a,arcs,root);self.selected=set()
    def compose(self,request):
        old=super().compose(request);base=old["refined"];seed=request["historical_seed"]+15101
        plan=copy.deepcopy(old["plan"]);cp=old["cadence"];hp=old["history"]
        N=len(base.x);prefix=old["opening_ticks"]
        cuts=[0]+np.cumsum([len(p["o"]) for p in plan]).tolist()
        keys=tm.tonal_context(hp,N);protected=set(hp["anchors"])
        options=sorted(self.arcs[request["style"]],key=source_rank,reverse=True)
        fresh=[s for s in options if (s["work"],tuple(s["span"])) not in self.selected] or options
        source=fresh[0];self.selected.add((source["work"],tuple(source["span"])))
        levels=pyramid(source["whole_profile"],N);activity=levels.sum(0)
        source_voice=resample(np.concatenate([d["contour"] for d in source["arc"]]),N)
        _,bach=self.grammar.sample(seed);arc=sd.adapt(source["arc"],bach)
        # Map the full source register contour into the inherited joint
        # vocabulary. Broader contour still passes through the parent's
        # dynamic programming for feasible harmonic target sonorities.
        st=self.model.states.numpy()
        for j,p in enumerate(arc):
            v=source_voice[cuts[j]:cuts[j+1]]
            lo,hi=np.percentile(st[:,0:4],5,axis=0),np.percentile(st[:,0:4],95,axis=0)
            anchor=np.median(base.x[:prefix,:4]-1,axis=0)
            relative=v-np.median(source_voice[:prefix],axis=0)
            p["contour"]=np.clip(anchor+resample(relative,8),lo,hi)
        intent=self.style_grammar.targets(arc,plan,hp,self.model.states)
        intent["contour"][:prefix]=base.x[:prefix,:4]-1
        attacks=base.o[:,:4].copy()
        assert np.array_equal(attacks,np.concatenate([p["o"] for p in plan]))
        # Keep a common rhythm skeleton initially. At each leaf the trained
        # refiner may add weak-position events in high-activity areas;
        # sparse areas may omit reattacks, not existing pitch changes.
        generated=base.x[:,:4].copy();nodes=[];leaves=[]
        pitch=np.zeros((N,4,129),np.float32)
        weight=np.zeros(N,np.float32)
        self.intent=intent
        links=na.motif_links(na.roles(self.root,source),cuts)
        def predict(a,b,depth):
            n=b-a;length=min(a,n)
            assert length>0
            # Two inputs: recent actual generated continuation, and
            # opening theme as the long-range reference. No future notes.
            prev=generated[a-length:a];po=attacks[a-length:a]
            first=generated[:min(prefix,n)];fo=attacks[:len(first)]
            prev_activity=float(activity[a-length:a].mean());cur_activity=float(activity[a:b].mean())
            ratio=float(np.exp(np.clip(.38*(cur_activity-prev_activity),-.45,.58)))
            old_span=np.ptp(source_voice[a-length:a],axis=0)
            new_span=np.ptp(source_voice[a:b],axis=0)
            gain=(new_span+2)/(old_span+2)
            center=np.mean(intent["contour"][a:b]+1,axis=0)
            kind=2 if ratio>1.12 else 0 if ratio<.9 else 3
            ks=[tm.scale(k) for k in keys[a:b]]
            chroma=chord_features(hp,a,b)
            def run(x,o):
                x,o=transformed_seed(x,o,n,center,ratio,gain,kind)
                xx,ff=rf.features(prev,po,x,o,np.array([k[0] for k in ks]),
                    np.array([k[1] for k in ks]),a%16,chroma,kind)
                with torch.inference_mode():
                    p,r=self.refiner(torch.from_numpy(xx)[None],torch.from_numpy(ff)[None])
                    return p[0].log_softmax(-1).numpy(),r[0].sigmoid().numpy()
            p1,r1=run(prev,po);p2,r2=run(first,fo)
            # At coarser nodes stronger opening identity; at leaf nodes
            # more recent developed material, so variation accumulates.
            blend=.58 if depth<2 else .74
            p=blend*p1+(1-blend)*p2
            r=blend*r1+(1-blend)*r2
            pitch[a:b]+=p;weight[a:b]+=1
            nodes.append(dict(start=a,end=b,depth=depth,preceding=[a-length,a],opening=[0,len(first)],
                              activity=cur_activity,ratio=ratio,kind=kind,gain=gain.tolist()))
            return r
        def regenerate(a,b,rhythm):
            # Alter rhythm only before the inherited arrival and away
            # from hard harmonic anchors. Density contrast uses empirical
            # activity rank rather than an imposed crescendo.
            phase=float(activity[a:b].mean());added=0;removed=0
            for k in range(a,b):
                i=max(j for j in range(len(cuts)-1) if cuts[j]<=k)
                if k in protected or k%4==0 or k>=cuts[i]+plan[i]["arrival"]:continue
                if attacks[k].all():continue
                for j in range(4):
                    if phase>.15 and rhythm[k-a,j]>.48 and not attacks[k,j]:
                        attacks[k,j]=True;added+=1
                    elif phase<-.25 and rhythm[k-a,j]<.22 and attacks[k,j] and base.x[k,j]==base.x[k-1,j]:
                        attacks[k,j]=False;removed+=1
            for i,p in enumerate(plan):
                p["o"]=attacks[cuts[i]:cuts[i+1]].copy();p["density"]=density(p["o"])
            assert all(attacks[t].all() for t in protected)
            orig_context=self.model.context;orig_scores=self.model.scores;at=[-1];hits=[0]
            def context(*args,**kw):
                at[0]+=1;return orig_context(*args,**kw)
            def scores(h,prev,mask,initial):
                z,p=orig_scores(h,prev,mask,initial);t=at[0];states=self.model.states
                if t<a:
                    ok=(states==torch.as_tensor(generated[t]-1)).all(1)
                    assert ok.any();z=z.masked_fill(~ok[None],-torch.inf)
                else:
                    root,minor=tm.scale(keys[t]);metric=0 if t%16==0 else 1 if t%4==0 else 2
                    for j in range(4):
                        if not int(mask[0])&(1<<j):continue
                        if weight[t]>0:
                            z=z+.85*torch.from_numpy(pitch[t,j]/weight[t])[states[:,j]+1][None]
                        if prev[0,j]>=0:
                            u=(int(prev[0,j])-root)%12;v=(states[:,j]-root).remainder(12)
                            z=z+.45*torch.from_numpy(self.key_motion[int(minor),j,metric,u])[v][None]*(states[:,j]>=0)
                    hits[0]+=int(t<b)
                return z,p
            with patch.object(self.model,"context",side_effect=context),patch.object(self.model,"scores",side_effect=scores):
                x,o,n,h=na.guided_story(self.style_grammar,self.model,self.harm,plan,cp,hp,intent,seed+a*173,links)
            assert np.array_equal(x[:a]+1,generated[:a])
            assert np.array_equal(o,attacks)
            generated[a:b]=x[a:b]+1
            leaves.append(dict(start=a,end=b,actual_joint_calls=hits[0],all_joint_calls=n,
                               added=added,removed=removed,actual_attacks=int(o[a:b].sum())))
        def develop(a,b,depth):
            # Recursive planning: higher-level prediction covers both
            # children, then the left child's realized music informs
            # the right child. An actual decoder realizes every leaf.
            rhythm=predict(a,b,depth)
            if b-a<=32:
                regenerate(a,b,rhythm);return
            # Prefer an actual phrase boundary; otherwise metric midpoint.
            candidates=[c for c in cuts if a<c<b]
            m=min(candidates,key=lambda c:abs(c-(a+b)/2)) if candidates else a+((b-a)//32)*16
            if m<=a or m>=b:m=(a+b)//2
            develop(a,m,depth+1);develop(m,b,depth+1)
        develop(prefix,N,0)
        assert np.array_equal(generated[:prefix],base.x[:prefix,:4])
        assert np.all((generated[1:]==generated[:-1])|attacks[1:])
        r=dict(old,plan=plan,cadence=cp,history=hp,o=attacks,mid=0,mode=0)
        # Real fifth voice over the entire continuously developed score;
        # retain the previous opening and evaluate new complete options.
        pool=[]
        for i in range(3):
            q=self.event_proposal(r,rec.Fragment(generated.copy(),attacks.copy(),()),request["line_seed"]+i*137)
            q.x[:prefix,4]=base.x[:prefix,4];q.o[:prefix,4]=base.o[:prefix,4]
            if q.x[prefix,4]!=q.x[prefix-1,4]:q.o[prefix,4]=True
            na.validate(r,q);pool.append(q)
        f=met.timeline(N,0,cuts);log=[]
        top=self.build_metric(pool,0,N,pool[0],f,cuts,log)
        q=max(top,key=lambda z:z.score);self.intent=None
        assert np.array_equal(q.x[:prefix],base.x[:prefix]) and np.array_equal(q.o[:prefix],base.o[:prefix])
        r.update(cumulative=q,reference=base,cumulative_contract=na.validate(r,q),development_nodes=nodes,
                 development_leaves=leaves,recursive_nodes=len(log),source=dict(work=source["work"],span=source["span"]),
                 activity=activity.tolist(),pyramid=levels.tolist())
        return r

def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical","recursive-time","directed","symphonic","narrative","contrast","tonal","refinement"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("cumulative-audition"))
    p.add_argument("--data",type=Path,default=Path("cumulative-data"))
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
    model=CumulativeMusic(a,arcs,root)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal","time_tree","refiner")}
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_previous";row=na.render(r["reference"],ident,a.out)
        assert met.notes(pm.PrettyMIDI(str(a.out/row["midi"])))==met.notes(pm.PrettyMIDI(str(a.refinement/"midi"/f"group{g:02d}_refined.mid")))
        row.update(model="previous",pair=str(g));tracks.append(row)
        q=r["cumulative"];ident=f"group{g:02d}_cumulative";row=na.render(q,ident,a.out);row.update(model="cumulative",pair=str(g));tracks.append(row)
        report=dict(group=g,source=r["source"],opening_ticks=r["opening_ticks"],nodes=r["development_nodes"],leaves=r["development_leaves"],
                    recursive_nodes=r["recursive_nodes"],activity=r["activity"],pyramid=r["pyramid"],
                    changed_ticks=(q.x!=r["reference"].x).sum(0).tolist(),
                    contract=r["cumulative_contract"],before=co.stats(r["reference"]),after=co.stats(q))
        reports.append(report);print("CUMULATIVE RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    (a.out/"catalog.json").write_text(json.dumps(dict(version=1,batch="cumulative",tracks=tracks,research_only=True),indent=2))
    print("PASS: refined parent reproduced, recursive left-to-right development, same opening, final cadence",flush=True)
if __name__=="__main__":main()
