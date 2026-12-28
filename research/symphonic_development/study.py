#!/usr/bin/env python3
"""Style-conditioned development without replacing the accepted directed composer.

Learn differing phrase shapes, attack profiles and harmonic pacing from real
symphonic excerpts. Preserve all prior generators, including directed targets,
functional cadence and recursive evaluation. This is a constrained pilot.
"""
import argparse, copy, importlib.util, json, random, shutil, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("directed_parent",ROOT/"research/directed_development/study.py")
dd=importlib.util.module_from_spec(spec);sys.modules[spec.name]=dd;spec.loader.exec_module(dd)
met=dd.met;rec=dd.rec
from lines import s3_checkout,read,PERC,tick
from form_phrase import density
from itertools import combinations

def load_arcs(root,name):
    folder=root/name/"annotations";raw=[]
    for f in sorted((folder/"note").glob("*.csv")):
        if PERC.search(f.stem):continue
        seq=[]
        for r in read(f):
            a=max(0,tick(r["onset"]));b=max(a+1,tick(r["offset"]));p=int(float(r["midi_number"]))+1
            if 1<=p<=128:seq.append((a,b,p))
        if seq:raw.append((f,seq))
    if not raw:return []
    n=max(b for f,seq in raw for a,b,p in seq);parts=[]
    for f,seq in raw:
        x=np.zeros(n,np.int16);o=np.zeros(n,bool);ok=True
        for a,b,p in seq:
            if x[a:b].any():ok=False;break
            x[a:b]=p;o[a]=True
        if not ok or not x.any():continue
        mel=np.zeros(n,bool);rp=folder/"orchestral_texture"/f.name
        if rp.exists():
            for r in read(rp):
                if "mel" in r["role"].lower():mel[max(0,tick(r["onset"])):min(n,tick(r["offset"]))]=True
        parts.append((f.stem,x,o,mel))
    if len(parts)<4:
        print("STYLE CORPUS",name,"excluded: strict parts",len(parts),flush=True);return []
    forms=read(folder/"form/form_analysis.csv")
    bounds=sorted({max(0,min(n,tick(r[k]))) for r in forms for k in ("phrase onset","phrase offset")})
    harm=read(folder/"form/harmony.csv")
    harmony_ticks=sorted({max(0,tick(r["onset"])) for r in harm if r.get("onset") not in ("",None)})
    if not harmony_ticks:raise ValueError("missing annotated harmony onset "+name)
    out=[]
    for i in range(len(bounds)-4):
        cuts=bounds[i:i+5];a,b=cuts[0],cuts[-1]
        if any(not 8<=v-u<=192 for u,v in zip(cuts,cuts[1:])) or b-a>512:continue
        pool=[q for q in parts if np.mean(q[1][a:b]>0)>=.4 and q[2][a:b].sum()>=5]
        if len(pool)<4:continue
        # Use actual role annotation to choose the main part; preserve
        # identities throughout all four phrases. Other voices are
        # representative register bands, not labeled SATB parts.
        lead=max(pool,key=lambda q:np.sum(q[3][a:b]&(q[1][a:b]>0)))
        others=[q for q in pool if q is not lead]
        def center(q):
            v=q[1][a:b];return float(np.median(v[v>0]))
        others.sort(key=center)
        lower=others[0];middle=others[len(others)//2];upper=others[-1]
        if len({q[0] for q in (lower,middle,upper,lead)})<4:continue
        group=[lower,middle,upper,lead]
        if any(np.mean((u[1][a:b]==v[1][a:b])&(u[1][a:b]>0))>.80 for u,v in combinations(group,2)):continue
        x=np.stack([q[1][a:b]-1 for q in group],1);o=np.stack([q[2][a:b] for q in group],1)
        # For pitch contour only interpolate across rests, never invent
        # sounding notes in the rhythmic or harmonic profile.
        filled=x.astype(float)
        for j in range(4):
            good=np.flatnonzero(x[:,j]>=0)
            filled[:,j]=np.interp(np.arange(len(x)),good,x[good,j])
        arc=[]
        for l,r in zip(cuts,cuts[1:]):
            sl=slice(l-a,r-a);chunks=np.array_split(np.arange(l-a,r-a),8)
            contour=np.array([filled[z].mean(0) for z in chunks])
            den=np.array([o[z].mean() for z in chunks])
            voices=np.array([o[z].mean(0) for z in chunks])
            # Keep actual relative harmonic-change timing, as learned
            # from annotated works, not a chord on every beat.
            hp=[(t-l)/(r-l) for t in harmony_ticks if l<=t<r]
            arc.append(dict(contour=contour,density=den,voice_density=voices,
                            harmony_phase=hp,source_length=r-l))
        out.append(dict(work=name,parts=[q[0] for q in group],arc=arc,span=cuts))
    print("STYLE CORPUS",name,"strict parts",len(parts),"four-phrase arcs",len(out),flush=True)
    return out

def adapt(style,reference):
    # Transfer relative movement without directly copying the source
    # pitches or forcing symphonic instrumentation into chorale ranges.
    src=np.concatenate([p["contour"] for p in style])
    ref=np.concatenate([p["contour"] for p in reference])
    anchor=np.median(ref,axis=0);center=np.median(src,axis=0)
    result=[]
    for s,r in zip(style,reference):
        # Keep distinct contours and their register movement; limit only
        # the mapping to the inherited joint sonority vocabulary's scope.
        d=copy.deepcopy(r)
        d["contour"]=anchor+np.clip(s["contour"]-center,-15,15)
        d["density"]=s["density"];d["voice_density"]=s["voice_density"]
        d["harmony_phase"]=s["harmony_phase"];d["source_length"]=s["source_length"]
        result.append(d)
    return result

def shape(v):
    a=np.asarray(v,float);return (a-a.mean(axis=0))/(.04+a.std(axis=0))
class StyleGrammar(dd.PhraseGrammar):
    def __init__(self,parent):
        self.__dict__.update(parent.__dict__)
    def plan(self,works,states,arc,seed):
        # Every candidate is constructed by the approved parent's actual
        # rhythm/phrase/cadence planner. Match cross-phrase contrast and
        # per-voice rhythmic activity, not just average chordal density.
        want=shape(np.concatenate([d["voice_density"] for d in arc]))
        choices=[]
        for i in range(8):
            q,cp=super().plan(works,states,arc,seed+i*137)
            actual=np.concatenate([np.array([z["o"][a].mean(0) for a in np.array_split(np.arange(len(z["o"])),8)]) for z in q])
            score=float(np.mean(np.abs(shape(actual)-want)))
            choices.append((score,q,cp))
        _,q,cp=min(choices,key=lambda z:z[0])
        # Keep the inherited register guide active, but adapt its soft
        # center and end to the new learned contour so it does not pull
        # every style toward the same static Bach tessitura.
        for p,d in zip(q,arc):
            reg=p["register"]
            reg["low"]=np.minimum(reg["low"],d["contour"].min(0)-2).tolist()
            reg["high"]=np.maximum(reg["high"],d["contour"].max(0)+2).tolist()
            reg["end"]=(.5*np.asarray(reg["end"])+.5*d["contour"][-1]).tolist()
        return q,cp

def pace(hp,plan,arc):
    # Important harmonic/cadential goals are immutable. Intermediate
    # harmonies remain a learned historical context but are not all
    # compulsory four-voice landings. Select the additional hard targets
    # from actual source harmonic-change timing.
    original=hp["anchors"];ts=sorted(original);keep={t for t in ts if original[t]["fixed"]}
    off=0
    for p,d in zip(plan,arc):
        n=len(p["o"])
        free=[t for t in ts if off<=t<off+n and t not in keep]
        if free:
            # Density learned relative to the source phrase duration:
            # map annotated harmonic-change positions to available attacks.
            phases=d["harmony_phase"]
            desired=min(len(free),max(1,round(len(phases)*n/max(1,d["source_length"]))))
            if phases:
                ids=np.linspace(0,len(phases)-1,desired).round().astype(int)
                for i in ids:
                    t=off+phases[i]*n
                    keep.add(min(free,key=lambda k:abs(k-t)))
            else:keep.add(free[0])
        off+=n
    anchors={t:original[t] for t in sorted(keep)}
    assert all(t in anchors for t in ts if original[t]["fixed"])
    # No hard clamp at omitted intermediate chords; keep the entire
    # original soft harmonic route active, including those chords.
    return dict(anchors=anchors,active=hp["active"]),ts
class SymphonicDevelopment(dd.DirectedDevelopmentMusic):
    def __init__(self,a,arcs):
        super().__init__(a);self.style_grammar=StyleGrammar(self.grammar)
        self.arcs=arcs;self.used=set()
    def compose(self,request):
        # Fully invoke accepted directed model first: all original
        # capabilities and actual generation must remain available.
        old=super().compose(request)
        seed=request["historical_seed"]+1701;style=request["style"]
        corpus=self.arcs[style]
        available=[q for q in corpus if (q["work"],tuple(q["span"])) not in self.used] or corpus
        # Prefer a different movement for the second Beethoven example
        # when possible, not just a different random seed.
        fresh=[q for q in available if not any(q["work"]==k[0] for k in self.used)] or available
        selected=random.Random(seed).choice(fresh)
        self.used.add((selected["work"],tuple(selected["span"])))
        ref,bach_arc=self.grammar.sample(seed)
        arc=adapt(selected["arc"],bach_arc)
        plan,cp=self.style_grammar.plan(self.train,self.model.states,arc,seed)
        full=self.planners[request["source"]].plan(plan,0,cp,seed+17)
        hp,original_ticks=pace(full,plan,arc)
        intent=self.style_grammar.targets(arc,plan,hp,self.model.states)
        attacks=np.concatenate([p["o"] for p in plan]).copy();attacks[0]=True
        r=dict(old,plan=plan,cadence=cp,history=hp,mid=0,mode=0,o=attacks)
        self.intent=intent;pool=[];calls=[]
        for i in range(5):
            x,o,n=self.style_grammar.guide(self.model,self.harm,plan,cp,hp,intent,seed+i*173)
            assert np.array_equal(o,attacks)
            q=self.proposal(r,x,o,request["line_seed"]+i*137)
            rec.assert_parent_contract(r,q.x,q.o);pool.append(q);calls.append(n)
        pool += [self.event_proposal(r,q,request["line_seed"]+501+i*137) for i,q in enumerate(pool[:3])]
        cuts=[0]+np.cumsum([len(p["o"]) for p in plan]).tolist()
        f=met.timeline(len(pool[0].x),0,cuts);log=[]
        top=self.build_metric(pool,0,len(pool[0].x),pool[0],f,cuts,log)
        q=max(top,key=lambda z:z.score);self.intent=None
        r.update(style_score=q,directed_reference=old["directed"],intent=intent,
                 contract=rec.assert_parent_contract(r,q.x,q.o),node_log=log,
                 source=dict(work=selected["work"],span=selected["span"],parts=selected["parts"]),
                 anchor_counts=dict(before=len(original_ticks),after=len(hp["anchors"])),generation_calls=calls)
        return r

def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical","recursive-time","directed"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("symphonic-development-audition"))
    p.add_argument("--data",type=Path,default=Path("symphonic-development-data"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","audio","midi"):(a.out/d).mkdir()
    root=s3_checkout(a.data/"s3")
    arcs={1:[],2:[]};held={}
    for style,pre in ((1,"be"),(2,"tc")):
        for i in range(1,5):
            q=load_arcs(root,pre+str(i))
            if i<4:arcs[style].extend(q)
            else:held[pre+str(i)]=len(q)
        if not arcs[style]:raise ValueError("no style phrase training arcs "+pre)
    print("STYLE ARCS",json.dumps(dict(train={k:len(v) for k,v in arcs.items()},held_out=held)),flush=True)
    model=SymphonicDevelopment(a,arcs)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal","time_tree")}
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    import pretty_midi as pm
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_directed_reference"
        row=met.render(r["directed_reference"],ident,a.out)
        assert met.notes(pm.PrettyMIDI(str(a.out/row["midi"])))==met.notes(pm.PrettyMIDI(str(a.directed/"midi"/f"group{g:02d}_directed_development.mid")))
        row.update(model="directed_reference",pair=str(g));tracks.append(row)
        ident=f"group{g:02d}_symphonic_development"
        q=r["style_score"];row=met.render(q,ident,a.out);row.update(model="symphonic_development",pair=str(g));tracks.append(row)
        report=dict(group=g,source=r["source"],anchor_counts=r["anchor_counts"],generation_calls=r["generation_calls"],
                    changed_pitch_ticks_per_voice=(q.x!=r["directed_reference"].x).sum(0).tolist(),
                    changed_event_ticks_per_voice=(q.o!=r["directed_reference"].o).sum(0).tolist(),
                    inherited_contract=r["contract"],metrics=dd.metrics(q,r))
        reports.append(report);print("STYLE DEVELOPMENT RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    (a.out/"corpus.json").write_text(json.dumps(dict(train={k:len(v) for k,v in arcs.items()},held_out=held),indent=2))
    payload=dict(version=1,batch="symphonic-development",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("PASS: directed baseline reproduced, symphonic phrase variety and harmonic pacing, frozen ancestors",flush=True)
if __name__=="__main__":main()
