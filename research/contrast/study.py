#!/usr/bin/env python3
"""Learn larger-scale contrast from actual score events; preserve NarrativeMusic."""
import argparse, copy, importlib.util, json, random, sys, itertools
from pathlib import Path
import numpy as np
import torch
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("narrative_parent",ROOT/"research/narrative/study.py")
na=importlib.util.module_from_spec(spec);sys.modules[spec.name]=na;spec.loader.exec_module(na)
sd=na.sd;met=na.met;rec=na.rec
from lines import read,tick,s3_checkout,PERC
from form_phrase import make_plan,cadence_plan,triad,density,collision,tonal

def orchestra_profile(root,work):
    folder=root/work/"annotations";events=[]
    for f in sorted((folder/"note").glob("*.csv")):
        if PERC.search(f.stem):continue
        for r in read(f):
            a=max(0,tick(r["onset"]));b=max(a+1,tick(r["offset"]));p=int(float(r["midi_number"]))
            if 0<=p<=127:events.append((a,b,p))
    if not events:raise ValueError("empty score "+work)
    n=max(b for a,b,p in events)
    attack=np.zeros(n);active=np.zeros((n,128),np.int32)
    for a,b,p in events:
        attack[a]+=1;active[a:b,p]+=1
    sounding=active>0
    span=np.zeros(n)
    for t in range(n):
        z=np.flatnonzero(sounding[t])
        if len(z):span[t]=z[-1]-z[0]
    chroma=np.stack([active[:,p::12].sum(1) for p in range(12)],1)
    chroma=chroma/np.maximum(1,chroma.sum(1,keepdims=True))
    turnover=np.r_[0,np.abs(np.diff(chroma,axis=0)).sum(1)]
    # Score-derived proxies, not measured expressive intensity or emotion.
    return np.stack([attack,active.sum(1),span,turnover],1)
def sections(f,span,n=32):
    z=f[span[0]:span[-1]]
    return np.array([v.mean(0) for v in np.array_split(z,n)])
def normalize(x):
    return (x-x.mean(0))/np.maximum(x.std(0),.03)
def contrast(q):
    # Variation across larger windows rather than transient isolated spikes.
    x=np.array(q["whole_profile"]);z=np.array([v.mean(0) for v in np.array_split(x,8)])
    return float(np.mean(np.ptp(z,axis=0)/np.maximum(z.mean(0),.03)))
def endpoint_examples(works):
    out=[]
    for name,mid,mode,ps in works:
        if mid!=0 or mode!=0:continue
        for i in range(len(ps)-3):
            p=ps[i:i+4]
            if not all(a["start"]+len(a["x"])==b["start"] for a,b in zip(p,p[1:])):continue
            goals=[triad(z["x"][-1]) for z in p]
            if None in goals or goals[1]!=(7,4) or goals[-1]!=(0,4):continue
            profile=np.array([[z["o"].mean(),np.mean([collision(x) for x in z["x"]]),np.mean([tonal(x,0) for x in z["x"]])] for z in p])
            out.append((name,goals,profile))
    return out
def select_goals(examples,arc,states,seed):
    # Retain the previous open middle and final cadence; learn other
    # destinations as a joint sequence rather than repeat dominant endings.
    allowed={triad(s) for s in states.numpy()}
    want=np.array([[d["density"].mean(),d["tension"][:,0].mean(),d["tension"][:,1].mean()] for d in arc])
    options=[]
    for name,goals,p in examples:
        if not set(goals)<=allowed or len(set(goals))<3:continue
        err=float(np.abs(normalize(p)-normalize(want)).mean())
        options.append((err,name,goals))
    if options:
        options.sort(key=lambda z:z[0])
        _,name,goals=random.Random(seed).choice(options[:min(5,len(options))])
        return name,goals
    # No invented corpus sequence: choose observed original phrase goals
    # from the actual joint vocabulary via the parent rhythm plans below.
    return None,None
def plan_contrast(model,arc,whole,seed):
    base,_,sizes=na.narrative_plan(model.style_grammar,model.train,model.model.states,arc,seed)
    # Learn/select whole human rhythm masks before notes are generated.
    # Match relative attack contrast at 2-bar scale to the full orchestra.
    cells=[]
    for i in range(40):
        try:
            cells.extend(make_plan(model.train,0,0,seed+211*i))
        except (ValueError,RuntimeError):continue
    if not cells:raise ValueError("empty learned rhythm pool")
    cells.sort(key=lambda p:float(p["o"].mean()))
    # Entire orchestra's density is an empirical relative signal. Map
    # its rank to the available human rhythm density distribution.
    w=np.array([v.mean(0) for v in np.array_split(whole,8)])
    intensity=normalize(w)[:,0]*.65+normalize(w)[:,1]*.35
    lo,hi=float(intensity.min()),float(intensity.max())
    u=(intensity-lo)/max(.001,hi-lo)
    chosen=[];rng=random.Random(seed);at=0;logs=[]
    for j,size in enumerate(sizes):
        local=[]
        for i in range(size):
            k=at+i;rank=int(round(u[k]*(len(cells)-1)))
            radius=max(2,len(cells)//12)
            opts=cells[max(0,rank-radius):min(len(cells),rank+radius+1)]
            if i==size-1:
                # Keep a feasible original cadence rhythm in final cell
                # of the piece; other ends retain observed arrivals.
                if j==3:opts=[base[-1]]
            p=copy.deepcopy(rng.choice(opts))
            if j==3 and i==size-1:
                n=len(p["o"]);shift=n-32
                p["o"]=p["o"][-32:].copy();p["arrival"]-=shift
            local.append(p)
            logs.append(dict(cell=k,wanted=float(u[k]),density=float(p["o"].mean())))
        chosen.append(na.merge_cells(local,arc[j]));at+=size
    name,goals=select_goals(model.goal_examples,arc,model.model.states,seed)
    if goals is None:
        goals=[p["goal"] for p in chosen]
        goals[1]=(7,4);goals[-1]=(0,4)
    for p,g in zip(chosen,goals):p["goal"]=g
    cp=cadence_plan(chosen,0,model.model.states)
    return chosen,cp,sizes,logs,name
class ContrastMusic(na.NarrativeMusic):
    def __init__(self,a,arcs,root):
        super().__init__(a,arcs,root)
        self.goal_examples=endpoint_examples(self.train)
        print("LEARNED ENDPOINT SEQUENCES",len(self.goal_examples),flush=True)
    def compose(self,request):
        old=super().compose(request)
        seed=request["historical_seed"]+5101
        source=max(self.arcs[request["style"]],key=contrast)
        # Choose a high-contrast actual excerpt, not a fabricated arch.
        _,bach=self.grammar.sample(seed);arc=sd.adapt(source["arc"],bach)
        whole=np.array(source["whole_profile"])
        plan,cp,sizes,rhythm,goal_source=plan_contrast(self,arc,whole,seed)
        hp,_=sd.pace(self.planners[request["source"]].plan(plan,0,cp,seed+17),plan,arc)
        intent=self.style_grammar.targets(arc,plan,hp,self.model.states)
        cuts=[0]+np.cumsum([len(p["o"]) for p in plan]).tolist()
        labels=na.roles(self.root,source);links=na.motif_links(labels,cuts)
        attacks=np.concatenate([p["o"] for p in plan]).copy();attacks[0]=True
        r=dict(old,plan=plan,cadence=cp,history=hp,o=attacks,mid=0,mode=0)
        self.intent=intent;pool=[];trace=[]
        for i in range(4):
            x,o,n,hits=na.guided_story(self.style_grammar,self.model,self.harm,plan,cp,hp,intent,seed+i*173,links)
            q=self.event_proposal(r,rec.Fragment(x+1,o,()),request["line_seed"]+i*137)
            na.validate(r,q);pool.append(q);trace.append(dict(joint_calls=n,motif_calls=hits))
        f=met.timeline(len(pool[0].x),0,cuts);log=[]
        top=self.build_metric(pool,0,len(pool[0].x),pool[0],f,cuts,log)
        q=max(top,key=lambda z:z.score);self.intent=None
        r.update(contrast_score=q,previous=old["story"],contrast_contract=na.validate(r,q),
                 contrast_source=source["work"],contrast_span=source["span"],source_profile=whole.tolist(),
                 goal_source=goal_source,cell_plan=rhythm,calls=trace,cuts=cuts)
        return r
def stats(q):
    cells=[]
    for a in range(0,len(q.x),32):
        x=q.x[a:a+32];o=q.o[a:a+32];notes=x[x>0]
        cells.append(dict(attacks=o.sum(0).tolist(),total=int(o.sum()),
            span=int(notes.max()-notes.min()) if len(notes) else 0,
            lead_range=int(np.ptp(x[:,3])),mean_lead=float(x[:,3].mean()-1)))
    return dict(cells=cells,attack_range=max(z["total"] for z in cells)-min(z["total"] for z in cells))
def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical","recursive-time","directed","symphonic","narrative"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("contrast-audition"))
    p.add_argument("--data",type=Path,default=Path("contrast-data"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","midi","audio"):(a.out/d).mkdir()
    root=s3_checkout(a.data/"s3");arcs={1:[],2:[]}
    for style,pre in ((1,"be"),(2,"tc")):
        for i in range(1,4):
            work=pre+str(i);arr=sd.load_arcs(root,work)
            if arr:
                f=orchestra_profile(root,work)
                for q in arr:q["whole_profile"]=sections(f,q["span"]).tolist()
            arcs[style].extend(arr)
    model=ContrastMusic(a,arcs,root)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal","time_tree")}
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_previous";row=na.render(r["previous"],ident,a.out)
        assert met.notes(pm.PrettyMIDI(str(a.out/row["midi"])))==met.notes(pm.PrettyMIDI(str(a.narrative/"midi"/f"group{g:02d}_narrative.mid")))
        row.update(model="previous",pair=str(g));tracks.append(row)
        q=r["contrast_score"];ident=f"group{g:02d}_contrast";row=na.render(q,ident,a.out);row.update(model="contrast",pair=str(g));tracks.append(row)
        report=dict(group=g,source=r["contrast_source"],span=r["contrast_span"],source_profile=r["source_profile"],
                    goal_source=r["goal_source"],cell_plan=r["cell_plan"],before=stats(r["previous"]),after=stats(q),
                    contract=r["contrast_contract"],generation_calls=r["calls"])
        reports.append(report);print("CONTRAST RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    (a.out/"catalog.json").write_text(json.dumps(dict(version=1,batch="contrast",tracks=tracks,research_only=True),indent=2))
    print("PASS: inherited narrative reproduced; full-score contrast-conditioned rhythm and goal generation",flush=True)
if __name__=="__main__":main()
