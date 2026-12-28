#!/usr/bin/env python3
"""Reject a predictor as a generator until it passes phrase-level controls.

S3 expert form and texture labels select single, unstitched monophonic melodic
parts. Actual timing, harmony and phrase boundaries retained. The experiment
compares original score phrases to matched synthetic corruptions, not listener
preferences; no song generation or production changes.
"""
import argparse, csv, hashlib, json, math, random, re, subprocess, sys
from bisect import bisect_right
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
from markov_composer import Chain,INTERVALS

PIN="f845a46314fc603259bbe9bdf773a7bb2d235295"
URL="https://github.com/iis-mctl/mctl-symphony-dataset.git"
TYPES=("pitch_shuffle","octave_alternation","rhythm_permutation","key_shift","fragment_swap")
COMPOSERS=("mo","be","dv","tc")

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def checkout(root):
    if not root.exists():
        root.mkdir(parents=True)
        subprocess.run(["git","init","-q",str(root)],check=True)
        subprocess.run(["git","-C",str(root),"fetch","--depth=1","--filter=blob:none",URL,PIN],check=True)
        subprocess.run(["git","-C",str(root),"sparse-checkout","init","--cone"],check=True)
        subprocess.run(["git","-C",str(root),"sparse-checkout","set"]+[f"symbolic_symphony_set/{c}{i}/annotations" for c in COMPOSERS for i in range(1,5)],check=True)
        subprocess.run(["git","-C",str(root),"checkout","--detach","-q","FETCH_HEAD"],check=True)
    actual=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if actual!=PIN:raise ValueError("source revision mismatch")
    return root/"symbolic_symphony_set"

def key(s):
    m=re.fullmatch(r"([A-Ga-g])([+\-#b]*)",s.strip())
    if not m:return -1,0
    letter=m.group(1);acc=m.group(2)
    pc=(dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[letter.upper()]+acc.count("+")+acc.count("#")-acc.count("-")-acc.count("b"))%12
    return pc,int(letter.islower())

@dataclass(frozen=True)
class Phrase:
    movement:str
    instrument:str
    start:float
    end:float
    theme:str
    section:str
    notes:tuple # (relative attack time, duration, pitch), measured in quarters
    harmony:tuple # (relative start, relative end, tonic pitch class, mode, roman)
    downbeats:tuple # relative measure boundaries

    def context(self,t):
        j=bisect_right(self.downbeats,t+1e-7)-1
        beat=t-self.downbeats[j] if j>=0 else t
        matches=[(pc,minor,roman) for a,b,pc,minor,roman in self.harmony if a-1e-7<=t<b-1e-7]
        pc,minor,roman=matches[-1] if matches else (-1,0,"?")
        return int(round(4*(beat%1)))%4,int(beat)%12,pc,minor,roman

def extract(root,movement):
    p=root/movement/"annotations"
    form=read(p/"form/form_analysis.csv")
    harmony=[(float(r["onset"]),float(r["offset"]),*key(r["key"]),r["roman number"]) for r in read(p/"form/harmony.csv")]
    down=sorted({float(r["onset"]) for r in read(p/"temporal_attributes/downbeat.csv")})
    parts={}
    for note in sorted((p/"note").glob("*.csv")):
        if re.search(r"timp|drum|cymbal|triangle|tam.?tam|percussion",note.stem,re.I):continue
        role=p/"orchestral_texture"/note.name
        if not role.exists():continue
        mel=[(float(r["onset"]),float(r["offset"])) for r in read(role) if r["role"].strip().lower()=="mel"]
        if not mel:continue
        n=sorted(set((float(r["onset"]),float(r["offset"]),int(float(r["midi_number"]))) for r in read(note)))
        parts[note.stem]=(mel,n)
    out=[]
    for r in form:
        a,b=float(r["phrase onset"]),float(r["phrase offset"])
        if not 4<=b-a<=96:continue
        options=[]
        for inst,(regions,notes) in parts.items():
            # Require a single annotated melodic part, not a top-note proxy or
            # a stitched line. Ignore mixed melody/accompaniment roles.
            inside=[(x,y,n) for x,y,n in notes if a<=x<b and y>x]
            if len(inside)<6:continue
            if any(y>z+1e-6 for (_,y,_),(z,_,_) in zip(inside,inside[1:])):continue
            duration=sum(min(y,b)-x for x,y,n in inside)
            if duration<=0:continue
            covered=sum(min(y,b)-x for x,y,n in inside if any(l<=x<h for l,h in regions))
            if covered/duration<.85 or duration/(b-a)<.40:continue
            score=covered/(b-a)
            options.append((score,inst,inside))
        if not options:continue
        _,inst,notes=max(options,key=lambda v:(v[0],v[1]))
        events=tuple((x-a,min(y,b)-x,n) for x,y,n in notes)
        hs=tuple((x-a,y-a,pc,mi,ro) for x,y,pc,mi,ro in harmony if y>a and x<b)
        db=tuple(t-a for t in down if a-16<=t<b)
        if len(hs)==0 or len(db)==0:continue
        out.append(Phrase(movement,inst,a,b,r.get("theme",r.get("part","unknown")),r.get("section","unknown"),events,hs,db))
    return out

def corrupt(q,kind,seed):
    rng=random.Random(seed);n=list(q.notes);p=[v[2] for v in n]
    if kind=="pitch_shuffle":
        # Preserve exact onset/duration and pitch histogram.
        rng.shuffle(p)
    elif kind=="octave_alternation":
        # Preserve pitch classes and every timing event, changing register.
        i=rng.randrange(0,max(1,len(p)-6))
        for j in range(i,min(len(p),i+8)):
            v=p[j]+(12 if (j-i)%2 else -12)
            p[j]=v if 24<=v<=108 else p[j]
    elif kind=="key_shift":
        # Changes the melody relative to the unchanged annotated harmony.
        shift=rng.choice((-2,-1,1,2))
        p=[v+shift for v in p]
    elif kind=="fragment_swap":
        # Preserve pitch inventory; break relationships between fragments.
        k=len(p)//3
        p=p[k:2*k]+p[:k]+p[2*k:]
    elif kind=="rhythm_permutation":
        # Preserve pitch order, total span, and IOI inventory; move attacks.
        gaps=[n[j+1][0]-n[j][0] for j in range(len(n)-1)]
        dur=[v[1] for v in n]
        rng.shuffle(gaps)
        at=n[0][0];out=[]
        for j,v in enumerate(n):
            maxd=gaps[j] if j<len(gaps) else q.end-q.start-at
            out.append((at,min(dur[j],maxd),v[2]))
            if j<len(gaps):at+=gaps[j]
        return replace(q,notes=tuple(out))
    else:raise ValueError(kind)
    return replace(q,notes=tuple((t,d,v) for (t,d,_),v in zip(n,p)))

def bucket(v):
    return round(math.log2(max(1/32,v))*2)

def note_tokens(q,joint):
    prev=None
    for t,d,p in q.notes:
        if prev is not None:
            old,op=prev
            dlt=max(-36,min(36,p-op));phase,beat,tonic,mi,roman=q.context(t)
            f=(phase,beat,mi,(-1 if tonic<0 else (op-tonic)%12),roman)
            sym=(dlt,bucket(t-old),bucket(d)) if joint else dlt
            yield f,sym
        prev=t,p

def learn_model(phrases,joint,order):
    model=Chain(order,None if joint else INTERVALS)
    for q in phrases:
        history=[]
        for f,s in note_tokens(q,joint):
            model.observe(history,f,s)
            history.append(s)
        model.prune()
    return model

def nll(q,m,joint):
    h=[];s=0.;n=0
    for f,v in note_tokens(q,joint):
        p=m.probability(h,f,v) if v in (m.alphabet or m.vocab) else .05/(m.total+.05*(len(m.vocab)+1))
        s-=math.log2(max(p,1e-12));n+=1;h.append(v)
    return s/max(1,n)

def features(q):
    ts=np.array([a for a,d,p in q.notes]);dur=np.array([d for a,d,p in q.notes]);p=np.array([p for a,d,p in q.notes]);v=np.diff(p);gap=np.diff(ts)
    rel=[];strong=[]
    for t,d,n in q.notes:
        phase,beat,k,mi,ro=q.context(t)
        if k>=0:
            rel.append((n-k)%12)
            if phase==0:strong.append((n-k)%12)
    def hist(x,size):
        return np.bincount(x,minlength=size)/max(1,len(x))
    leap=np.abs(v)>7
    # Features capture observed relationships; no fixed musical quality label.
    reversal=np.mean(v[1:]*v[:-1]<0) if len(v)>1 else 0
    octave_flip=np.mean((v[1:]==-v[:-1])&(np.abs(v[1:])==12)) if len(v)>1 else 0
    cells=list(zip(v.tolist(),np.round(gap*4).astype(int).tolist()))
    motifs=[tuple(cells[i:i+3]) for i in range(max(0,len(cells)-2))]
    repeat=1-len(set(motifs))/max(1,len(motifs))
    quartiles=[float(np.mean(x)-p[0]) for x in np.array_split(p,4)]
    return np.r_[np.mean(np.abs(v)),np.std(v),np.ptp(p),np.mean(leap),
        np.mean(v==0),np.mean(np.abs(v)==12),reversal,octave_flip,
        np.mean(gap),np.std(gap),np.mean(dur),np.std(dur),
        np.mean(np.abs(v)/(gap+.05)),dur[-1]/max(.05,np.median(dur)),
        (p[-1]-p[0]),repeat,quartiles,hist(rel,12),hist(strong,12),
        np.mean(dur[:-1]/np.maximum(gap,.001)),
        np.mean(leap & (gap<.5)),np.mean((np.abs(v)<=2)&(gap>=1))]

def matched(q):
    seed=int(hashlib.sha256(f"{q.movement}:{q.start}:{q.instrument}".encode()).hexdigest()[:8],16)
    for kind in TYPES:
        r=corrupt(q,kind,seed)
        if r.notes!=q.notes:yield kind,r

def evaluate(data):
    results=[]
    for held in COMPOSERS:
        train=[q for q in data if not q.movement.startswith(held)]
        test=[q for q in data if q.movement.startswith(held)]
        if len(train)<10 or len(test)<4:continue
        old=learn_model(train,False,6)
        joint=learn_model(train,True,6)
        x=[];y=[]
        for q in train:
            f=features(q)
            for kind,c in matched(q):
                delta=f-features(c);x.extend([delta,-delta]);y.extend([1,0])
        rank=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=.1,max_iter=1000)).fit(x,y)
        stats={k:dict(n=0,interval=0.,joint=0.,phrase=0.) for k in TYPES}
        def win(v):return 1. if v>1e-9 else .5 if abs(v)<=1e-9 else 0.
        for q in test:
            f=features(q);a=nll(q,old,False);b=nll(q,joint,True)
            for kind,c in matched(q):
                row=stats[kind];row["n"]+=1
                row["interval"]+=win(nll(c,old,False)-a)
                row["joint"]+=win(nll(c,joint,True)-b)
                row["phrase"]+=win(float(rank.decision_function([f-features(c)])[0]))
        for k,r in stats.items():
            for m in ("interval","joint","phrase"):
                r[m]=r[m]/r["n"] if r["n"] else None
        report=dict(heldout_composer=held,train_phrases=len(train),test_phrases=len(test),matched=stats)
        print("PHRASE EVALUATION",json.dumps(report),flush=True);results.append(report)
    if not results:raise ValueError("no independent composer fold")
    return results

def self_test():
    q=Phrase("be1","violin1",0.,8.,"1st","exposition",tuple((float(i),.5,60+i%5) for i in range(8)),((0.,8.,0,0,"I"),),(0.,4.))
    assert q.context(4.5)[:3]==(2,0,0)
    for kind in TYPES:
        c=corrupt(q,kind,4)
        assert len(c.notes)==len(q.notes)
        assert np.isfinite(features(c)).all()
        assert all(b[0]>=a[0]+a[1]-1e-6 for a,b in zip(c.notes,c.notes[1:]))
    print("PASS: timing, corruption and feature invariants",flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,default=Path("phrase-score-data"));p.add_argument("--fixture",action="store_true");p.add_argument("--out",type=Path,default=Path("markov-phrase-study"))
    a=p.parse_args();self_test();a.out.mkdir(parents=True,exist_ok=False)
    root=a.data if a.fixture else checkout(a.data);data=[];audit=[]
    for c in COMPOSERS:
        for i in range(1,5):
            name=c+str(i)
            if a.fixture and not (root/name).exists():continue
            q=extract(root,name);data+=q
            row=dict(movement=name,usable_phrases=len(q),instruments=sorted({x.instrument for x in q}))
            audit.append(row);print("CORPUS PHRASES",json.dumps(row),flush=True)
    report=dict(source=PIN,fixture=a.fixture,audit=audit,folds=evaluate(data),
                limitations="Matched synthetic perturbations only; not human aesthetic judgment. Excludes mixed/polyphonic or weakly annotated parts. No generated songs.")
    (a.out/"evaluation.json").write_text(json.dumps(report,indent=2))
    (a.out/"NOTICE.txt").write_text("S3 score and annotations, pinned source; research only. No original notes or scores redistributed.\n")

if __name__=="__main__":main()
