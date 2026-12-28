#!/usr/bin/env python3
"""Chronological DCML Markov experiment (noncommercial research).
Compare iid, first order, variable order, and theme-memory audition arms.
This is score learning, not audio or a full polyphonic/orchestral engine.
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
from markov_composer import Model,make_piece,catalog_piece,generate,BAR
from composer_ai import load_catalog,candidate,validate

STAGES=("baroque","classical","beethoven","romantic","tchaikovsky")
MANIFEST=ROOT/"research/history/sources.json"

def fraction(s):
    try:return Fraction(str(s))
    except (TypeError,ValueError,ZeroDivisionError):return None

def work_group(source,name):
    if source=="ABC":return name.split("_")[0]
    if source in ("mozart_piano_sonatas","beethoven_piano_sonatas"):
        return name.split("-")[0]
    if source=="bach_en_fr_suites":
        m=re.match(r"BWV\d+",name,re.I)
        if m:return m[0]
    if source=="jc_bach_sonatas":
        m=re.match(r".*?op\d+no\d+",name,re.I)
        if m:return m[0]
    return name

def get_source(src,root):
    dest=root/src["name"]
    if not dest.exists():
        dest.mkdir(parents=True)
        subprocess.run(["git","init","-q",str(dest)],check=True)
        subprocess.run(["git","-C",str(dest),"fetch","--depth=1",src["url"],src["revision"]],check=True)
        subprocess.run(["git","-C",str(dest),"checkout","--detach","-q","FETCH_HEAD"],check=True)
    actual=subprocess.check_output(["git","-C",str(dest),"rev-parse","HEAD"],text=True).strip()
    if actual!=src["revision"]:
        raise ValueError("unexpected revision "+actual)
    return dest

def score_piece(path):
    """Extract top staff's highest attacking note; a melody proxy, not voice
    separation. Other attacks/held notes act as observed harmonic context.
    Map each notated measure to 16 phase units; other meters are rescaled.
    No score from the held-out work supplies training transitions."""
    with path.open(encoding="utf-8-sig",newline="") as f:
        raw=list(csv.DictReader(f,delimiter="\t"))
    parsed=[]
    for r in raw:
        try:
            mc=int(r["mc"]);staff=int(r["staff"]);p=int(r["midi"])
            a=fraction(r["mc_onset"]);d=fraction(r["duration_qb"]);meter=fraction(r["timesig"])
        except (KeyError,TypeError,ValueError):
            continue
        if None in (a,d,meter) or meter<=0 or a<0 or d<=0 or not 0<=p<=127:
            continue
        if r.get("gracenote","").strip().lower() not in ("","0","false","nan"):
            continue
        t=min(BAR-1,round(a/meter*BAR))
        length=max(1,min(BAR-t,round(d/(4*meter)*BAR)))
        parsed.append((mc,staff,t,p,length,r.get("tied","")))
    if not parsed:
        return None
    lo=min(r[0] for r in parsed);hi=max(r[0] for r in parsed)
    if hi-lo>10000:
        raise ValueError("unexpected measure count")
    staff=min(r[1] for r in parsed)
    top={}
    for mc,s,t,p,d,tie in parsed:
        at=(mc-lo)*BAR+t
        if s==staff and tie not in ("0","-1") and (at not in top or p>top[at][0]):
            top[at]=(p,d)
    lead=[(t,p,d) for t,(p,d) in top.items()]
    backing=[]
    for mc,s,t,p,d,tie in parsed:
        at=(mc-lo)*BAR+t
        if s!=staff or at not in top or top[at][0]!=p:
            backing.append((at,p,d))
    piece=make_piece(path.name,hi-lo+1,lead,backing)
    return piece if len(piece.lead)>=24 and piece.bars>=4 else None

def split(src,pieces):
    groups=sorted({work_group(src,p.name.removesuffix(".notes.tsv")) for p in pieces},
                  key=lambda n:hashlib.sha256((src+n).encode()).hexdigest())
    if len(groups)<2:
        raise ValueError("fewer than 2 independent work groups for "+src)
    held=set(groups[::5])
    tr=[p for p in pieces if work_group(src,p.name.removesuffix(".notes.tsv")) not in held]
    va=[p for p in pieces if work_group(src,p.name.removesuffix(".notes.tsv")) in held]
    return tr,va,sorted(set(groups)-held),sorted(held)

def dataset(root,fixture=False):
    train=defaultdict(list);valid=defaultdict(list);audit=[]
    for src in json.loads(MANIFEST.read_text())["sources"]:
        dest=root/src["name"] if fixture else get_source(src,root)
        if fixture and not dest.exists():
            continue
        pieces=[];skipped=[]
        for p in sorted((dest/"notes").glob("*.notes.tsv")):
            q=score_piece(p)
            if q is None:skipped.append(p.name)
            else:pieces.append(q)
        tr,va,tg,vg=split(src["name"],pieces)
        train[src["stage"]].extend(tr);valid[src["stage"]].extend(va)
        row=dict(source=src["name"],revision=src["revision"],train=len(tr),heldout=len(va),
                 train_notes=sum(len(p.lead) for p in tr),heldout_notes=sum(len(p.lead) for p in va),
                 train_groups=tg,heldout_groups=vg,skipped=skipped)
        audit.append(row);print("CORPUS",json.dumps(row),flush=True)
    return train,valid,audit

def score(model,pieces):
    pitch_n=pitch_bits=rhythm_n=rhythm_bits=oov=0
    for p in pieces:
        q=model.score(p)
        pitch_bits+=q["pitch"][0];pitch_n+=q["pitch"][1]
        rhythm_bits+=q["bar_rhythm"][0];rhythm_n+=q["bar_rhythm"][1]
        oov+=q["rhythm_oov"]
    if not pitch_n:
        raise ValueError("empty pitch evaluation")
    return dict(pitch_events=pitch_n,pitch_bits_per_event=pitch_bits/pitch_n,
                rhythm_known_bars=rhythm_n,rhythm_oov_bars=oov,
                rhythm_bits_per_known_bar=rhythm_bits/rhythm_n if rhythm_n else None,
                pitch_contexts=len(model.pitch.tables),pruned_pitch_contexts=model.pitch.pruned)

def audition(models,out,stage,render=False):
    rows,stages=load_catalog()
    options=[(r,s) for r,s in zip(rows,stages) if s.get("genre")=="orchestra"]
    items=[]
    for g,(row,st) in enumerate(options,1):
        piece=catalog_piece(row)
        for k,(order,mem) in enumerate(((1,False),(6,False),(6,True))):
            seed=20261219+g
            ident=f"{stage}-group{g:02d}-order{order}"+("-theme" if mem else "")
            events=generate(models[order],piece,seed,memory=mem)
            c=candidate(row,st,events,"melody",seed,ident)
            c["genre"]="orchestra";c["condition"]=ident
            c["score"]["file"]="ai-"+ident+".mp3"
            c["score"]["title"]=c["stage"]["title"]=ident
            validate(c["score"],c["stage"])
            items.append(c)
            if render:
                from preview_composer import render as render_audio
                from render_audio import midi
                (out/"audio").mkdir(exist_ok=True)
                (out/"midi").mkdir(exist_ok=True)
                midi(c["score"],out/"midi"/("ai-"+ident+".mid"))
                result=render_audio(c["score"],out/"audio"/c["score"]["file"])
                print("RENDER",json.dumps(result),flush=True)
    return items

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("markov-corpora"))
    p.add_argument("--out",type=Path,default=Path("markov-study"))
    p.add_argument("--fixture",action="store_true",help="local subset, no revision verification; not a full evaluation")
    p.add_argument("--render",action="store_true")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    tr,va,audit=dataset(a.data,a.fixture)
    models={k:Model(k) for k in (0,1,6)}
    evaluations=[];tracks=[]
    for name in STAGES:
        if a.fixture and not tr[name]:
            continue
        if not tr[name] or not va[name]:
            raise ValueError("missing training or held-out stage "+name)
        before={str(k):score(m,va[name]) for k,m in models.items()} if evaluations else None
        for piece in tr[name]:
            for m in models.values():m.learn(piece)
        after={str(k):score(m,va[name]) for k,m in models.items()}
        result=dict(stage=name,train_works=len(tr[name]),heldout_works=len(va[name]),before=before,after=after)
        evaluations.append(result)
        print("MARKOV EVALUATION",json.dumps(result),flush=True)
        (a.out/"evaluation.json").write_text(json.dumps(dict(fixture=a.fixture,corpus=audit,stages=evaluations),indent=2))
        if name in ("beethoven","tchaikovsky"):
            tracks.extend(audition(models,a.out,name,a.render))
    if not tracks and a.fixture and evaluations:
        tracks.extend(audition(models,a.out,evaluations[-1]["stage"],a.render))
    if not tracks:
        raise ValueError("no auditions")
    (a.out/"candidates.json").write_text(json.dumps(dict(version=1,research_only=True,candidates=tracks,failures=[]),indent=2))
    (a.out/"NOTICE.txt").write_text("DCML annotated scores CC BY-NC-SA 4.0; historical corpus and derivatives research only. No source scores included. See COMPOSER-MARKOV.md.\n")
    print("PASS: chronological score-based Markov training and validated paired auditions",len(tracks),flush=True)
if __name__=="__main__":
    main()
