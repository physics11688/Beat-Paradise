#!/usr/bin/env python3
"""Inheritance baseline: replay the accepted historical pipeline end to end.

This is deliberately NOT a new learned model. It makes the previous structural
capabilities executable parent contracts, tests actual calls and exact note
reproduction, and gives future research a base class to extend.
"""
import argparse, copy, hashlib, importlib.util, json, sys, shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"research/history"),str(ROOT/"tools"),str(ROOT/"research/symphony")]
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
historical=load_module("inherited_historical","research/history/audition.py")
symphonic=load_module("inherited_symphonic","research/symphony/audition.py")
from phrase_lm import extract,split,signature,PhraseLM
from form_phrase import make_plan,linked_plans,cadence_plan,cadence_stats,form_stats,Harmony
from meter_lm import events,diagnostics,RES
from lines import Lines

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def notes(midi):
    step=60/96/RES
    # Compare exact MIDI-grid note starts, durations, pitch, and instrument.
    # Same writer, same nominal timing in the two paths.
    return [(p.name,p.program,sorted((n.pitch,round(n.start/step),round(n.end/step),n.velocity) for n in p.notes)) for p in midi.instruments]
def make_midi(x,o):
    m=pm.PrettyMIDI(initial_tempo=96)
    m.time_signature_changes=[pm.TimeSignature(4,4,0)]
    m.instruments=[pm.Instrument(19,name=n) for n in ("Bass","Tenor","Alto","Soprano")]
    step=60/96/RES
    for r,t,p,d in events(x,o):
        m.instruments[r].notes.append(pm.Note([76,63,66,82][r],p,t*step,(t+d*.98)*step))
    return m
def lookup(catalog,id):
    return next(q for q in catalog if q["id"]==id)
class MusicalFoundation:
    """Trial 3-5: actual joint-pitch decoder, meter, duration and rhythm."""
    def __init__(self,paths):
        self.paths=paths
        ck=torch.load(paths.phrase/"model.pt",map_location="cpu",weights_only=False)
        report=json.loads((paths.phrase/"training.json").read_text())
        data,_=extract();self.train,self.valid=split(data)
        assert [w[0] for w in self.train]==report["train_works"]
        assert [w[0] for w in self.valid]==report["validation_works"]
        states=sorted({tuple(z) for _,_,_,ps in self.train for p in ps for z in p["x"]})
        assert states==ck["states"],"parent vocabulary changed"
        self.model=PhraseLM(states);self.model.load_state_dict(ck["state"]);self.model.eval();self.model.requires_grad_(False)
        self.harm=Harmony(self.train,states)
        self.signatures={signature(p["x"]) for _,_,_,ps in data for p in ps}
    def compose(self,request):
        seed=request["historical_seed"]
        plan=make_plan(self.train,0,0,seed)
        return dict(request=request,plan=plan,trace=["MusicalFoundation:make_plan"],mid=0,mode=0)
class DirectedPhraseMusic(MusicalFoundation):
    """Trial 6-10: regular hypermeter, phrase goals, cadence, motif recurrence."""
    def compose(self,request):
        r=super().compose(request)
        _,plan=linked_plans(r["plan"],r["mid"]);r["plan"]=plan
        r["cadence"]=cadence_plan(plan,r["mode"],self.model.states)
        assert len(np.concatenate([p["o"] for p in plan]))==128
        assert plan[len(plan)//2-1]["goal"]==(7,4) and plan[-1]["goal"]==(0,4)
        r["trace"]+=["DirectedPhraseMusic:linked_plans","DirectedPhraseMusic:cadence_plan"]
        return r
class HistoricalMusic(DirectedPhraseMusic):
    """Trial 11-12: historical harmony, under inherited phrase constraints."""
    def __init__(self,paths):
        super().__init__(paths)
        hist=torch.load(paths.history/"tchaikovsky.pt",map_location="cpu",weights_only=False)
        lib=historical.chord_library(hist["vocab"],self.model.states)
        self.planners={style:historical.Planner(hist,source,self.model.states,lib) for style,source in historical.STYLES}
    def compose(self,request):
        r=super().compose(request)
        plan=r["plan"];cp=r["cadence"];seed=request["historical_seed"]
        hp=self.planners[request["source"]].plan(plan,r["mid"],cp,seed+17)
        with patch.object(self.model,"context",wraps=self.model.context) as recurrent, \
             patch.object(self.model,"scores",wraps=self.model.scores) as joint, \
             patch.object(self.harm,"prior",wraps=self.harm.prior) as harmony, \
             patch.object(historical,"motion_cost",wraps=historical.motion_cost) as motion:
            x,o=historical.guided(self.model,self.harm,plan,r["mid"],r["mode"],seed,
                                 counterpoint=True,functional=cp,linked=True,history=hp)
            counts=dict(joint_context=recurrent.call_count,joint_scores=joint.call_count,
                        harmonic_prior=harmony.call_count,counterpoint_motion=motion.call_count)
        assert all(v>0 for v in counts.values()),"inactive foundation capability"
        cs=cadence_stats(x,o,plan,cp);fs=form_stats(x,o,r["mid"]);hs=historical.summary(x,hp)
        assert cs["all_chords"] and cs["all_targets"] and fs["question_answer"] and hs["all_in_chord"]
        d=diagnostics(x,o,r["mid"])
        assert d["soprano_notes"]>=8 and d["distinct_sonorities"]>=5 and np.all(x[:,3]>=0)
        offset=0
        for p in plan:
            n=len(p["o"]);assert signature(x[offset:offset+n]) not in self.signatures;offset+=n
        r.update(x=x,o=o,history=hp,calls=counts,form=fs,cadence_stats=cs,harmony=hs)
        r["trace"]+=["HistoricalMusic:Planner.plan","HistoricalMusic:guided(counterpoint,functional,linked,history)"]
        return r
class SymphonicMusic(HistoricalMusic):
    """Trial 13-14: original learned conditional lines, parent score is active."""
    def __init__(self,paths):
        super().__init__(paths)
        ck=torch.load(paths.lines/"lines.pt",map_location="cpu",weights_only=False)
        assert ck["res"]==RES and ck["styles"]==["beethoven5-8","beethoven9","tchaikovsky6"]
        self.lines=Lines();self.lines.load_state_dict(ck["state"]);self.lines.eval();self.lines.requires_grad_(False)
    def compose(self,request):
        r=super().compose(request)
        # Feed the freshly generated parent's score through the same MIDI
        # boundary as the accepted Trial 14. Do not read historical reference
        # MIDI as input to the child. Reference is only used to test output.
        path=self.paths.out/"parent-midi"/(request["historical_id"]+".mid")
        make_midi(r["x"],r["o"]).write(str(path))
        actual=pm.PrettyMIDI(str(path))
        expected=pm.PrettyMIDI(str(self.paths.historical/"midi"/path.name))
        assert notes(actual)==notes(expected),"historical parent note regression: "+path.name
        parts,f,attacks=symphonic.load_base(path)
        # Original sampler at the accepted seed; identical checkpoint,
        # accompaniment and all local cadence/recurrence constraints.
        y=symphonic.generate(self.lines,f,attacks,request["style"],request["line_seed"],True)
        expected=pm.PrettyMIDI(str(self.paths.accepted/"midi"/(request["accepted_id"]+".mid")))
        target=np.stack([symphonic.raster(i)[0] for i in expected.instruments[-2:]],1)
        assert np.array_equal(y,target),"accepted child note regression: "+request["accepted_id"]
        r.update(parts=parts,lines=y,parent_note_match=True,child_frame_match=True)
        r["trace"]+=["SymphonicMusic:generate(fresh_parent_score)"]
        return r

def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("inheritance-audit"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","midi","audio"):(a.out/d).mkdir()
    model=SymphonicMusic(a)
    old={k:v.clone() for k,v in model.model.state_dict().items()};old_lines={k:v.clone() for k,v in model.lines.state_dict().items()}
    historical_catalog=json.loads((a.historical/"catalog.json").read_text())["tracks"]
    accepted_catalog=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    audit=[];tracks=[]
    for group in (1,2,3):
        for label,style,source in symphonic.STYLES:
            hid=f"group{group:02d}_{source}"
            aid=f"group{group:02d}_{label}_joint"
            h=lookup(historical_catalog,hid);s=lookup(accepted_catalog,aid)
            request=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),
                         line_seed=int(s["seed"]),source=source,style=style)
            r=model.compose(request)
            report=dict(request=request,trace=r["trace"],actual_calls=r["calls"],form=r["form"],
                        parent_note_match=r["parent_note_match"],child_frame_match=r["child_frame_match"])
            audit.append(report)
            print("PASS INHERITANCE",json.dumps(report),flush=True)
            # Render again with original rendering function, compare serialized
            # note events, not MP3 bytes (encoder/environment may vary).
            row=symphonic.render(r["parts"],r["lines"],"joint",aid,a.out)
            assert notes(pm.PrettyMIDI(str(a.out/row["midi"])))==notes(pm.PrettyMIDI(str(a.accepted/"midi"/(aid+".mid"))))
            row.update(model=label,seed=request["line_seed"],pair=str(group),reproduced=True)
            tracks.append(row)
    assert len(audit)==len(tracks)==9
    assert all(torch.equal(v,old[k]) for k,v in model.model.state_dict().items())
    assert all(torch.equal(v,old_lines[k]) for k,v in model.lines.state_dict().items())
    report=dict(accepted_baseline="Trial 14",runs=audit,model_unchanged=True,lines_unchanged=True,
                sources={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/"tools/phrase_lm.py",ROOT/"tools/form_phrase.py",ROOT/"research/history/audition.py",ROOT/"research/symphony/audition.py")},
                checkpoints={k:digest(v) for k,v in dict(phrase=a.phrase/"model.pt",history=a.history/"tchaikovsky.pt",lines=a.lines/"lines.pt").items()})
    (a.out/"inheritance.json").write_text(json.dumps(report,indent=2))
    payload=dict(version=1,batch="inheritance-baseline",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research-only reproduction of previously accepted Trial 14. See COMPOSER-INHERITANCE.md. No new learned music or quality claim.\n")
    print("PASS: 9 complete parent-child reproductions; actual parent calls, note identity and frozen checkpoints verified",flush=True)
if __name__=="__main__":main()
