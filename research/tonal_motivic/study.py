#!/usr/bin/env python3
"""Extend the accepted contrast composer with tonal context and developed motifs.
Keep the parent generation and all frozen decoders; compare the same opening.
"""
import argparse, copy, importlib.util, json, random, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import pretty_midi as pm
from music21 import roman
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("contrast_parent",ROOT/"research/contrast/study.py")
co=importlib.util.module_from_spec(spec);sys.modules[spec.name]=co;spec.loader.exec_module(co)
na=co.na;sd=co.sd;met=co.met;rec=co.rec
from lines import read,tick,s3_checkout
from form_phrase import density,triad
MAJOR={0,2,4,5,7,9,11};MINOR={0,2,3,5,7,8,10}
def scale(label):
    try:
        rn=roman.RomanNumeral(label,"C");root=rn.root().pitchClass
        return root, label.lstrip("b#")[0].islower()
    except Exception:return 0,False
def parse_local(label):
    root,minor=scale(label)
    return {(root+p)%12 for p in (MINOR if minor else MAJOR)}
def corpus_keys(works):
    # Learn actual chromatic usage, distinguishing approach/resolution
    # and metric phase. C-normalized Bach major/minor corpus, no blanket
    # penalty for chromatic notes. Relative scale degree, not pitch name.
    count=np.ones((2,4,3,2,12,12),np.float32)*.25
    for _,mid,mode,ps in works:
        for p in ps:
            x=p["x"];o=p["o"]
            for j in range(4):
                ev=[(t,int(x[t,j])%12) for t in range(len(x)) if o[t,j] and x[t,j]>=0]
                for (a,u),(b,v),(c,w) in zip(ev,ev[1:],ev[2:]):
                    phase=(b+p["phase"])%16
                    m=0 if phase==0 else 1 if phase%4==0 else 2
                    off=int(v not in (MINOR if mode else MAJOR))
                    count[mode,j,m,off,u,v]+=1
    prob=count.sum(3)
    return np.log(prob/prob.sum(-1,keepdims=True))
def theme_pairs(root,arcs):
    # Empirical transformations of annotated recurrent themes; compare
    # event densities and relative pitch trajectories, never copy notes.
    rows={1:[],2:[]}
    for style,items in arcs.items():
        for q in items:
            labels=na.roles(root,q)
            for i in range(4):
                for j in range(i+1,4):
                    l=str(labels[i]["theme"]).strip()
                    if not l or l.lower() in ("none","nan","unknown","-") or l!=str(labels[j]["theme"]).strip():continue
                    a,b=q["arc"][i],q["arc"][j]
                    x=a["contour"]-a["contour"][0]
                    y=b["contour"]-b["contour"][0]
                    # Learned least squares shape transform per voice.
                    fac=np.clip((x*y).sum(0)/(1+(x*x).sum(0)),-1.5,2.5)
                    residual=y-x*fac
                    rows[style].append(dict(work=q["work"],theme=l,factor=fac,
                        residual=residual, density_ratio=(b["voice_density"].mean(0)+.02)/(a["voice_density"].mean(0)+.02)))
    return rows
def tonal_plan(planner,plan,cp,seed,source,prefix):
    # Run the actual historical learned planner. Then use its existing
    # library and language model to choose a persistent local-key region,
    # not isolated foreign chords. Start and final functional cadence stay.
    original=planner.plan(plan,0,cp,seed)
    fixed=original["anchors"];times=sorted(fixed);total=len(original["active"])
    candidates={}
    for e in planner.lib:
        if e["local"]=="I":continue
        candidates.setdefault(e["local"],[]).append(e)
    choices=[]
    off=0
    for i,p in enumerate(plan):
        end=off+len(p["o"])
        if i in (1,2):
            ts=[t for t in times if max(prefix,off)<=t<end and not fixed[t]["fixed"]]
            if len(ts)>=2:choices.append((i,ts))
        off=end
    # Use learned local-key probabilities conditioned on inherited
    # chord history. No claim that a label alone proves modulation.
    tokens=[];last="I";rng=torch.Generator().manual_seed(seed+99)
    anchors={};active=[None]*total;region={}
    with torch.inference_mode():
        for j,t in enumerate(times):
            end=times[j+1] if j+1<len(times) else total
            old=fixed[t];chosen=None
            pred=planner.model(torch.tensor([tokens]),torch.tensor([planner.sid])) if tokens else None
            for i,ts in choices:
                if t==ts[0]:
                    keys=[k for k,v in candidates.items() if len(v)>=2]
                    if not keys:continue
                    s=torch.stack([pred[1][0,-1].log_softmax(0)[planner.maps[1][k]] for k in keys])
                    v,idx=s.topk(min(5,len(keys)))
                    region[i]=keys[int(idx[torch.multinomial((v/.9).softmax(0),1,generator=rng)])]
                if t in ts and i in region:
                    opts=candidates[region[i]]
                    # End each local region with a feasible local tonic
                    # if present; penultimate may favor a local dominant
                    # through the learned history probabilities.
                    if t==ts[-1]:
                        tonic=[e for e in opts if e["chord"] in ("I","i")]
                        if tonic:opts=tonic
                    elif len(ts)>=3 and t==ts[-2]:
                        dom=[e for e in opts if e["chord"] in ("V","V7")]
                        if dom:opts=dom
                    logits=pred[0][0,-1].log_softmax(0)
                    v,idx=torch.stack([logits[e["ci"]] for e in opts]).topk(min(8,len(opts)))
                    chosen=opts[int(idx[torch.multinomial((v/.85).softmax(0),1,generator=rng)])]
            if chosen is None:a=copy.deepcopy(old)
            else:a=dict(mask=chosen["mask"],chord=chosen["chord"],local=chosen["local"],tones=chosen["tones"],fixed=True)
            anchors[t]=a
            idx=int(torch.where(a["mask"])[0][0]);p=planner.states[idx]
            d=rec.historical.Fraction(end-t,4)
            den=str(min(16,int(round(np.concatenate([q["o"] for q in plan])[t:end].sum()/max(.25,float(d))))))
            tokens.append(planner.token([a["chord"],a["local"],"0",str(d) if d<=16 else "16+","4/4",str(rec.historical.Fraction(t%16,16)),"none","none",den,str(int(p[3])%12),str(int(p[3])//12),str(int(p[0])%12),str(min(7,int(p[3]-p[0])//6))]))
            for k in range(t,end):active[k]=torch.tensor(a["tones"])
    return dict(anchors=anchors,active=active),region
def tonal_context(hp,n):
    keys=["I"]*n
    ts=sorted(hp["anchors"])
    for i,t in enumerate(ts):
        end=ts[i+1] if i+1<len(ts) else n
        keys[t:end]=[hp["anchors"][t]["local"]]*(end-t)
    return keys
class TonalMotivicMusic(co.ContrastMusic):
    def __init__(self,a,arcs,root):
        super().__init__(a,arcs,root)
        self.key_motion=corpus_keys(self.train);self.transforms=theme_pairs(root,arcs)
        print("LEARNED THEME TRANSFORMS",{k:len(v) for k,v in self.transforms.items()},flush=True)
    def compose(self,request):
        old=super().compose(request);base=old["contrast_score"]
        seed=request["historical_seed"]+8101
        source=next(q for q in self.arcs[request["style"]] if q["work"]==old["contrast_source"] and q["span"]==old["contrast_span"])
        _,bach=self.grammar.sample(seed);arc=sd.adapt(source["arc"],bach)
        plan=copy.deepcopy(old["plan"]);cp=old["cadence"];prefix=len(plan[0]["o"])
        cuts=[0]+np.cumsum([len(p["o"]) for p in plan]).tolist()
        # Keep the opening's rhythm and all fixed phrase/functional targets.
        # Later rhythms reuse parent contrast plans; optional learned
        # transformation changes only non-anchor lead attacks.
        transforms=self.transforms[request["style"]]
        tr=random.Random(seed).choice(transforms) if transforms else None
        if tr is not None:
            for i in (1,2):
                p=plan[i];o=p["o"].copy();n=len(o);ratio=float(tr["density_ratio"][3])
                ref=plan[0]["o"][:,3]
                for t in range(1,p["arrival"]):
                    if o[t].all() or t%4==0:continue
                    k=min(len(ref)-1,int(t*len(ref)/n))
                    if ratio>=1 and ref[k] and (t%2==0 or ratio>1.5):o[t,3]=True
                    elif ratio<.85 and not ref[k] and t%2:o[t,3]=False
                p["o"]=o;p["density"]=density(o)
        hp,regions=tonal_plan(self.planners[request["source"]],plan,cp,seed+17,source,prefix)
        # Preserve original realized opening exactly. Its harmonic masks
        # must agree with that opening; do not regenerate a different theme.
        parent_hp=old["history"]
        hp["anchors"]={t:a for t,a in hp["anchors"].items() if t>=prefix}
        hp["anchors"].update({t:a for t,a in parent_hp["anchors"].items() if t<prefix})
        hp["active"][:prefix]=parent_hp["active"][:prefix]
        keys=tonal_context(hp,len(base.x))
        intent=self.style_grammar.targets(arc,plan,hp,self.model.states)
        # Earlier music becomes a generative condition for every later
        # phrase, not merely its first bar. Use learned transformation
        # of relative contour, weighted by actual source recurrence.
        links=na.motif_links(na.roles(self.root,source),cuts)
        for i in range(1,4):
            a,b=cuts[i:i+2];src=base.x[:prefix,:4]-1
            rel=np.stack([np.interp(np.linspace(0,prefix-1,b-a),np.arange(prefix),src[:,j]) for j in range(4)],1)
            rel=rel-rel[0]
            fac=tr["factor"] if tr is not None else np.ones(4)
            residual=np.stack([np.interp(np.linspace(0,7,b-a),np.arange(8),tr["residual"][:,j]) for j in range(4)],1) if tr is not None else 0
            target=intent["contour"][a]+rel*fac+residual
            intent["contour"][a:b]=.55*intent["contour"][a:b]+.45*target
        intent["contour"][:prefix]=base.x[:prefix,:4]-1
        attacks=np.concatenate([p["o"] for p in plan]).copy();attacks[0]=True
        r=dict(old,plan=plan,cadence=cp,history=hp,o=attacks,mid=0,mode=0)
        self.intent=intent;pool=[];trace=[]
        for i in range(4):
            orig_context=self.model.context;orig_scores=self.model.scores;at=[-1];hits=[0,0]
            def context(*args,**kw):
                at[0]+=1;return orig_context(*args,**kw)
            def scores(h,prev,mask,initial):
                z,p=orig_scores(h,prev,mask,initial);t=at[0]
                states=self.model.states
                if t<prefix:
                    want=torch.as_tensor(base.x[t,:4]-1)
                    ok=(states==want).all(1);assert ok.any()
                    z=z.masked_fill(~ok[None],-torch.inf);hits[0]+=1
                else:
                    root,minor=scale(keys[t]);phase=0 if t%16==0 else 1 if t%4==0 else 2
                    for j in range(4):
                        if not int(mask[0])&(1<<j) or prev[0,j]<0:continue
                        a=(int(prev[0,j])-root)%12;b=(states[:,j]-root).remainder(12)
                        z=z+.45*torch.from_numpy(self.key_motion[int(minor),j,phase,a])[b][None]*(states[:,j]>=0)
                    hits[1]+=1
                return z,p
            with patch.object(self.model,"context",side_effect=context),patch.object(self.model,"scores",side_effect=scores):
                x,o,n,h=na.guided_story(self.style_grammar,self.model,self.harm,plan,cp,hp,intent,seed+i*173,links)
            assert np.array_equal(x[:prefix],base.x[:prefix,:4]-1)
            q=self.event_proposal(r,rec.Fragment(x+1,o,()),request["line_seed"]+i*137)
            # Fifth voice opening is preserved as well; boundary must be
            # a real attack if its held pitch changes.
            q.x[:prefix,4]=base.x[:prefix,4];q.o[:prefix,4]=base.o[:prefix,4]
            if q.x[prefix,4]!=q.x[prefix-1,4]:q.o[prefix,4]=True
            na.validate(r,q);pool.append(q);trace.append(dict(joint=n,opening=hits[0],tonal=hits[1],recurrence=h))
        f=met.timeline(len(base.x),0,cuts);log=[]
        top=self.build_metric(pool,0,len(base.x),pool[0],f,cuts,log)
        q=max(top,key=lambda z:z.score);self.intent=None
        assert np.array_equal(q.x[:prefix],base.x[:prefix]) and np.array_equal(q.o[:prefix],base.o[:prefix])
        chromatic=[]
        for t in range(len(q.x)):
            for j in range(4):
                if q.o[t,j] and q.x[t,j]>0 and (q.x[t,j]-1)%12 not in parse_local(keys[t]):
                    chromatic.append([t,j,int(q.x[t,j]-1),keys[t]])
        r.update(tonal_score=q,previous=base,tonal_contract=na.validate(r,q),regions=regions,
                 key_path=[dict(tick=t,key=hp["anchors"][t]["local"],chord=hp["anchors"][t]["chord"]) for t in sorted(hp["anchors"])],
                 chromatic=chromatic,opening_ticks=prefix,transform=None if tr is None else dict(work=tr["work"],theme=tr["theme"],factor=tr["factor"].tolist(),density_ratio=tr["density_ratio"].tolist()),trace=trace)
        return r
def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical","recursive-time","directed","symphonic","narrative","contrast"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("tonal-motivic-audition"))
    p.add_argument("--data",type=Path,default=Path("tonal-motivic-data"))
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
    model=TonalMotivicMusic(a,arcs,root)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal","time_tree")}
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_previous";row=na.render(r["previous"],ident,a.out)
        assert met.notes(pm.PrettyMIDI(str(a.out/row["midi"])))==met.notes(pm.PrettyMIDI(str(a.contrast/"midi"/f"group{g:02d}_contrast.mid")))
        row.update(model="previous",pair=str(g));tracks.append(row)
        q=r["tonal_score"];ident=f"group{g:02d}_tonal_motivic";row=na.render(q,ident,a.out);row.update(model="tonal_motivic",pair=str(g));tracks.append(row)
        report=dict(group=g,opening_ticks=r["opening_ticks"],regions=r["regions"],key_path=r["key_path"],
                    chromatic_events=r["chromatic"],transform=r["transform"],trace=r["trace"],contract=r["tonal_contract"],
                    changed_ticks=(q.x!=r["previous"].x).sum(0).tolist(),before=co.stats(r["previous"]),after=co.stats(q))
        reports.append(report);print("TONAL MOTIVIC RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    (a.out/"catalog.json").write_text(json.dumps(dict(version=1,batch="tonal-motivic",tracks=tracks,research_only=True),indent=2))
    print("PASS: previous contrast score and opening preserved; new tonal regions and theme development",flush=True)
if __name__=="__main__":main()
