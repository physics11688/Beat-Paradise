#!/usr/bin/env python3
"""A continuous musical narrative, not concatenated completed songs."""
import argparse, copy, importlib.util, itertools, json, random, subprocess, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("symphonic_parent",ROOT/"research/symphonic_development/study.py")
sd=importlib.util.module_from_spec(spec);sys.modules[spec.name]=sd;spec.loader.exec_module(sd)
dd=sd.dd;met=sd.met;rec=sd.rec
from form_phrase import cadence_plan,cadence_stats,density,triad
from lines import s3_checkout,read,tick
def roles(root,example):
    rows=read(root/example["work"]/"annotations/form/form_analysis.csv")
    out=[]
    for a,b in zip(example["span"],example["span"][1:]):
        def overlap(r):
            return max(0,min(b,tick(r["phrase offset"]))-max(a,tick(r["phrase onset"])))
        r=max(rows,key=overlap)
        out.append(dict(theme=r.get("theme","") if overlap(r)>0 else "",
                        section=r.get("section","") if overlap(r)>0 else ""))
    return out
def partition(lengths):
    # Quantize the *relative* annotated phrase durations to a 16-bar
    # experimental form. Use actual two-bar rhythm building blocks.
    wanted=np.array(lengths,float);wanted*=8/wanted.sum()
    possible=[]
    for cuts in itertools.combinations(range(1,8),3):
        sizes=np.diff([0,*cuts,8])
        if sizes.max()>4:continue
        possible.append((float(np.square(sizes-wanted).sum()),sizes))
    return min(possible,key=lambda z:z[0])[1].tolist()
def merge_cells(cells,arc):
    n=sum(len(p["o"]) for p in cells);last=copy.deepcopy(cells[-1])
    last["o"]=np.concatenate([p["o"] for p in cells])
    last["arrival"]=n-len(cells[-1]["o"])+cells[-1]["arrival"]
    last["density"]=density(last["o"])
    d=arc["contour"];t=arc["tension"]
    last["profile"]=np.column_stack([t.reshape(4,2,2).mean(1),(d[:,3]-d[0,3]).reshape(4,2).mean(1)])
    last["register"]["low"]=np.minimum(last["register"]["low"],d.min(0)-2).tolist()
    last["register"]["high"]=np.maximum(last["register"]["high"],d.max(0)+2).tolist()
    last["register"]["end"]=(.5*np.array(last["register"]["end"])+.5*d[-1]).tolist()
    return last
def narrative_plan(grammar,works,states,arc,seed):
    sizes=partition([d["source_length"] for d in arc])
    # These are RHYTHM plans only, not generated or cadenced audio blocks.
    # Merge their masks into variable length phrases BEFORE generating notes.
    cells=[]
    for k in range(2):
        q,_=grammar.plan(works,states,arc,seed+k*277);cells.extend(q)
    out=[];at=0
    for k,n in enumerate(sizes):
        out.append(merge_cells(cells[at:at+n],arc[k]));at+=n
    out[1]["goal"]=(7,4);out[-1]["goal"]=(0,4)
    # Only the actual final phrase gets the full functional closing cadence.
    cp=cadence_plan(out,0,states)
    return out,cp,sizes
def validate(r,q):
    x=q.x[:,:4]-1;o=q.o[:,:4]
    assert np.array_equal(o,r["o"])
    assert np.all((x[1:]==x[:-1])|o[1:])
    for t,a in r["history"]["anchors"].items():
        assert set(int(p)%12 for p in x[t] if p>=0)<=set(a["tones"])
    at=0;goals=[]
    for p in r["plan"]:
        n=len(p["o"]);goal=triad(x[at+n-1])
        assert goal==p["goal"]
        goals.append(dict(end=at+n,goal=list(goal)))
        at+=n
    assert at==256 and tuple(goals[1]["goal"])==(7,4) and tuple(goals[-1]["goal"])==(0,4)
    c=cadence_stats(x,o,r["plan"],r["cadence"])
    assert c["all_chords"] and c["all_targets"]
    return dict(goals=goals,cadence=c)
def motif_links(roles,cuts):
    # Match actual source theme labels. Unknown/empty labels are not
    # evidence of thematic identity. Use relative positions, not pitches.
    seen={};links=[]
    for i,r in enumerate(roles):
        label=str(r["theme"]).strip()
        if label.lower() in ("","none","nan","unknown","-"):continue
        if label in seen:
            j=seen[label]
            links.append(dict(source=cuts[j],target=cuts[i],length=min(16,cuts[j+1]-cuts[j],cuts[i+1]-cuts[i]),theme=label))
        else:seen[label]=i
    return links
def guided_story(grammar,model,harm,plan,cp,hp,intent,seed,links):
    # Retain inherited directed guide and all old joint decoder operations.
    # Add a relative motif transformation driven by real theme recurrence.
    # The reference is this composition's generated earlier voice trajectory.
    orig_context=model.context;orig_scores=model.scores
    seen=[];at=[-1];hits=[0]
    def context(*args,**kw):
        at[0]+=1
        if at[0]>0:seen.append(args[0][0,0].detach().cpu().numpy().copy())
        return orig_context(*args,**kw)
    def scores(h,prev,mask,initial):
        z,p=orig_scores(h,prev,mask,initial);t=at[0]
        for l in links:
            a,b,n=l["source"],l["target"],l["length"]
            if not b<t<b+n or a+t-b>=len(seen) or b>=len(seen):continue
            first=seen[a];later=seen[b];ref=seen[a+t-b];target=later+ref-first
            active=torch.tensor((first>=0)&(later>=0)&(ref>=0))
            err=(model.states-torch.tensor(target)).abs()*active
            z=z-.16*err.sum(1)[None];hits[0]+=1
        return z,p
    with patch.object(model,"context",side_effect=context),patch.object(model,"scores",side_effect=scores):
        x,o,n=grammar.guide(model,harm,plan,cp,hp,intent,seed)
    assert at[0]==len(x)-1
    return x,o,n,hits[0]
class NarrativeMusic(sd.SymphonicDevelopment):
    def __init__(self,a,arcs,root):
        super().__init__(a,arcs);self.root=root
    def compose(self,request):
        old=super().compose(request)
        seed=request["historical_seed"]+3101
        source=next(q for q in self.arcs[request["style"]] if q["work"]==old["source"]["work"] and q["span"]==old["source"]["span"])
        labels=roles(self.root,source)
        _,bach=self.grammar.sample(seed);arc=sd.adapt(source["arc"],bach)
        plan,cp,sizes=narrative_plan(self.style_grammar,self.train,self.model.states,arc,seed)
        full=self.planners[request["source"]].plan(plan,0,cp,seed+17)
        hp,_=sd.pace(full,plan,arc)
        intent=self.style_grammar.targets(arc,plan,hp,self.model.states)
        cuts=[0]+np.cumsum([len(p["o"]) for p in plan]).tolist()
        links=motif_links(labels,cuts)
        attacks=np.concatenate([p["o"] for p in plan]).copy();attacks[0]=True
        r=dict(old,plan=plan,cadence=cp,history=hp,o=attacks,mid=0,mode=0)
        self.intent=intent;pool=[];trace=[]
        for i in range(4):
            x,o,n,hits=guided_story(self.style_grammar,self.model,self.harm,plan,cp,hp,intent,seed+i*173,links)
            # The previous event model generates the fifth voice with one
            # continuous recurrent history over the entire 16 bars.
            base=rec.Fragment(x+1,o,())
            q=self.event_proposal(r,base,request["line_seed"]+i*137)
            validate(r,q);pool.append(q);trace.append(dict(joint_calls=n,motif_calls=hits,ticks=len(x)))
        f=met.timeline(len(pool[0].x),0,cuts);log=[]
        top=self.build_metric(pool,0,len(pool[0].x),pool[0],f,cuts,log)
        q=max(top,key=lambda z:z.score);self.intent=None
        r.update(story=q,previous=old["style_score"],story_contract=validate(r,q),
                 story_source=source["work"],phrase_bars=[2*n for n in sizes],
                 phrase_roles=labels,theme_links=links,story_trace=trace,story_nodes=log,
                 story_cuts=cuts)
        return r
def render(q,ident,out):
    m=met.make_midi(q.x[:,:4]-1,q.o[:,:4])
    for j,p in enumerate(m.instruments):
        p.program=(42,48,48,73)[j]
        for n in p.notes:n.velocity=(64,53,53,84)[j]
    inst=pm.Instrument(68,name="Continuous counterline");step=60/96/4
    for t,p,d in met.voice.event_list(q.x[:,4],q.o[:,4]):
        if p:inst.notes.append(pm.Note(69,p-1,t*step,(t+d-.02)*step))
    assert inst.notes
    m.instruments.append(inst)
    path=out/"midi"/(ident+".mid");wav=out/(ident+".wav");audio=out/"audio"/(ident+".mp3")
    m.write(str(path));assert met.notes(pm.PrettyMIDI(str(path)))==met.notes(m)
    subprocess.run(["fluidsynth","-ni","-R","0","-C","0","-g","0.6","-r","44100","-F",str(wav),str(met.symphonic.SF),str(path)],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(wav),"-af","apad,loudnorm=I=-18:TP=-1.5:LRA=11","-t",str(len(q.x)*step+.35),"-c:a","libmp3lame","-b:a","160k",str(audio)],check=True);wav.unlink()
    return dict(id=ident,genre="Continuous 16-bar narrative",audio="audio/"+audio.name,midi="midi/"+path.name,duration=len(q.x)*step+.35)
def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical","recursive-time","directed","symphonic"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("narrative-audition"))
    p.add_argument("--data",type=Path,default=Path("narrative-data"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","midi","audio"):(a.out/d).mkdir()
    assert sum(partition([2,3,5,6]))==8
    root=s3_checkout(a.data/"s3");arcs={1:[],2:[]}
    for style,pre in ((1,"be"),(2,"tc")):
        for i in range(1,4):arcs[style].extend(sd.load_arcs(root,pre+str(i)))
    model=NarrativeMusic(a,arcs,root)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal","time_tree")}
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_previous";row=met.render(r["previous"],ident,a.out)
        assert met.notes(pm.PrettyMIDI(str(a.out/row["midi"])))==met.notes(pm.PrettyMIDI(str(a.symphonic/"midi"/f"group{g:02d}_symphonic_development.mid")))
        row.update(model="previous",pair=str(g));tracks.append(row)
        ident=f"group{g:02d}_narrative";q=r["story"];row=render(q,ident,a.out);row.update(model="narrative",pair=str(g));tracks.append(row)
        profiles=[]
        for l,u in zip(r["story_cuts"],r["story_cuts"][1:]):
            profiles.append(dict(start=l,end=u,attacks=q.o[l:u].sum(0).tolist(),
                ranges=[int(np.ptp(v[v>0])) if np.any(v>0) else 0 for v in q.x[l:u].T]))
        report=dict(group=g,source=r["story_source"],phrase_bars=r["phrase_bars"],theme_roles=r["phrase_roles"],
                    theme_links=r["theme_links"],calls=r["story_trace"],nodes=len(r["story_nodes"]),
                    contract=r["story_contract"],profiles=profiles)
        reports.append(report);print("NARRATIVE RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    payload=dict(version=1,batch="narrative",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("PASS: inherited previous MIDI reproduced, continuous 16-bar generation, variable phrase durations, final cadence",flush=True)
if __name__=="__main__":main()
