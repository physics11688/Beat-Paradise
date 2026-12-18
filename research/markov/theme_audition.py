#!/usr/bin/env python3
"""Theme-first audition: original explicit seed and cadence plan, constrained
motivic variation, then a learned whole-phrase ranker. No random-note baseline.
The ranker is trained on annotated S3 phrases, not listener preferences.
"""
import argparse, ctypes as C, ctypes.util, itertools, json, math, random, subprocess, sys, wave
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from phrase_validation import Phrase,extract,matched,features,COMPOSERS,checkout

# Original 2-bar motif A and contrasting 1-bar motif B. Relative to D minor.
# Pitch numbers are MIDI; durations are quarter-note units. No copied excerpt.
A=( (62,1),(69,1),(65,.5),(67,.5),(69,1) )
ANSWER=( (70,1.5),(69,.5),(67,1),(64,1) )
B=( (72,1.5),(69,.5),(67,.5),(65,.5),(69,1) )
# Pitch, rhythm and chord targets are explicitly designed together. The
# remaining events are variants of these patterns; chord plan is not learned.
CHORDS={"i":(2,5,9),"iv":(7,10,2),"V":(9,1,4,7),"III":(5,9,0),
        "VI":(10,2,5),"VII":(0,4,7),"iiø":(4,7,10,2),"Irel":(5,9,0),"Vrel":(0,4,7,10)}
BASS={"i":50,"iv":43,"V":45,"III":41,"VI":46,"VII":48,"iiø":40,"Irel":41,"Vrel":48}
# A antecedent, A consequent, B contrast, A return. Harmonic near-term
# cadence anchors are precommitted, instead of optimized by the ranker.
PLAN=[
 ("i","i"),("iv","V"),("i","VI"),("iv","V"),
 ("i","i"),("iv","V"),("VI","V"),("V","i"),
 ("Irel","Irel"),("Vrel","Vrel"),("VI","iv"),("iiø","V"),
 ("i","i"),("iv","V"),("VI","V"),("V","i")]
# Templates derive from seed contour and cadence goals, not source phrases.
# (reference pitches, durations); pitch decoder may transform non-seed bars.
REF=[
 A,ANSWER,((65,1),(69,1),(74,1.5),(72,.5)),((70,1),(67,1),(69,2)),
 A,ANSWER,((70,1),(74,1),(73,1),(69,1)),((64,1),(73,1),(74,2)),
 B,((74,1),(72,1),(70,.5),(69,.5),(67,1)),((70,1),(74,1),(72,1),(70,1)),((67,1),(70,1),(73,2)),
 A,ANSWER,((70,1),(74,1),(73,1),(69,1)),((64,1),(73,1),(74,2))]
FIX={0,1,4,12};ANC={3:69,7:74,11:73,15:74}
KEYPC=2
SCALE={0,2,4,5,7,9,10}
def chord_at(bar,t):return PLAN[bar][int(t>=2)]
def pcs_at(bar,t):return set(CHORDS[chord_at(bar,t)])
def slots(bar):
    t=0.
    for p,d in REF[bar]:
        yield t,d,p;t+=d
    assert t==4

def variants(start,prev,rng,beam=48):
    """Beam search with joint timing/harmony and motif proximity. Keep original
    seed intact and maintain long notes and cadence anchors."""
    beams=[(0.,[],prev)]
    for bar in range(start,start+4):
        for t,d,ref in slots(bar):
            pc=pcs_at(bar,t)
            allowed=[p for p in range(60,79) if p%12 in SCALE or p%12 in pc]
            if bar in FIX:allowed=[ref]
            if bar in ANC and t+d==4:allowed=[ANC[bar]]
            if bar not in FIX and (t%2==0 or d>=1.5):
                allowed=[p for p in allowed if p%12 in pc] or allowed
            options=[]
            for cost,m,last in beams:
                for p in allowed:
                    interval=p-last if last is not None else 0
                    if last is not None and abs(interval)>(12 if bar==start and t==0 else 9):continue
                    # Hard harmony on anchor notes, chromatic tenderness only
                    # where the real chord includes the pitch.
                    c=cost+.14*abs(p-ref)+.025*(p-ref)**2
                    if abs(interval)>5:c+=.20*(abs(interval)-5)
                    if m and len(m)>1:
                        old=m[-1][2]-m[-2][2]
                        if old==-interval and abs(interval)>=9:c+=4.
                    if p%12 not in pc:c+=.30
                    # Preserve strong contour of the reference motif.
                    if m:
                        old_ref=m[-1][3]
                        target=ref-old_ref
                        c+=.09*abs(interval-target)
                    # A tiny seeded perturbation explores alternatives; not
                    # a Markov sampling process.
                    c+=rng.random()*.12
                    options.append((c,m+[(4*(bar-start)+t,d,p,ref)],p))
            if not options:raise ValueError("no feasible motif continuation")
            options.sort(key=lambda x:x[0]);beams=options[:beam]
    return beams

def as_phrase(seq,bar):
    hs=[]
    for i in range(4):
        for half,k in enumerate(PLAN[bar+i]):
            hs.append((i*4+2*half,i*4+2*(half+1),KEYPC,1,k))
    return Phrase("original","piano",0.,16.,"A" if bar!=8 else "B","original",
                  tuple((t,d,n) for t,d,n,ref in seq),tuple(hs),(0.,4.,8.,12.))
def ranker(root):
    data=[]
    for c in COMPOSERS:
        for i in range(1,5):
            name=c+str(i)
            if (root/name).exists():data+=extract(root,name)
    if len(data)<30:raise ValueError("not enough genuine annotated phrases")
    x=[];y=[]
    for q in data:
        f=features(q)
        for _,c in matched(q):
            a=f-features(c);x.extend((a,-a));y.extend((1,0))
    x=np.asarray(x)
    scale=np.maximum(np.std(x,axis=0),.02)
    model=LogisticRegression(C=.1,max_iter=1000).fit(x/scale,y)
    return (lambda v:model.decision_function(np.asarray(v)/scale)),len(data)
def compose(model,seed=812):
    rng=random.Random(seed);mel=[];debug=[];prev=None
    for bar in (0,4,8,12):
        bank=variants(bar,prev,rng)
        # Keep only a closely matched bank. The empirical ranker selects the
        # most intact phrase among feasible variants, not arbitrary noise.
        minimum=bank[0][0];bank=[x for x in bank if x[0]<=minimum+2.5]
        f=np.stack([features(as_phrase(x[1],bar)) for x in bank])
        scores=model(f-f[0])
        # Standardize rank within the bank so it cannot overwhelm constraints.
        z=(scores-scores.mean())/max(.1,scores.std())
        j=max(range(len(bank)),key=lambda k:.45*z[k]-(bank[k][0]-minimum))
        cost,seq,prev=bank[j]
        mel.extend((t+bar*4,d,n) for t,d,n,ref in seq)
        debug.append(dict(bar=bar+1,candidates=len(bank),cost=cost,minimum=minimum,rank=float(scores[j]),baseline_rank=float(scores[0]),notes=len(seq)))
    return mel,debug

def accompaniment(mel):
    """Sparse chamber accompaniment: bass and gently voiced broken chords.
    Explicit tonal design. No percussion, no constant ostinato over melody."""
    out=[]
    # Low cello and two piano registers, held strings below lead range.
    lines={"i":(53,57,62),"iv":(50,55,58),"V":(52,55,61),"VI":(50,53,58),
           "Irel":(53,57,60),"Vrel":(52,55,58),"iiø":(50,55,58),"III":(53,57,60),"VII":(52,55,60)}
    for b in range(16):
        for half,k in enumerate(PLAN[b]):
            at=b*4+2*half
            vel=48+(3 if 8<=b<12 else 0)
            bass=BASS[k]
            out.append((1,at,bass,1.94,vel+8))
            a=lines[k]
            # Different patterns at the cadential bar; all accompaniment
            # voices recede at the conclusion. No overlap with the lead.
            if b in (3,7,11,15):
                for n in a:out.append((2,at,n,1.9,vel-6))
            else:
                out.extend(((2,at,a[0],1.7,vel),(2,at+.5,a[1],1.4,vel-7),(2,at+1,a[2],.9,vel-10)))
    return out
def events(mel):
    out=accompaniment(mel)
    for t,d,n in mel:
        b=int(t//4);beat=t%4
        # Deliberately mild humanized dynamics/phrasing, not random velocity.
        envelope=[0,2,5,-3,0,3,7,-6,3,7,9,-1,0,3,8,-8][b]
        vel=76+envelope+(3 if beat==0 else 0)
        dur=d*(.95 if d<1 else .985)
        if b==15 and beat>=2:dur=d
        out.append((0,t,n,dur,vel))
    return out

def render(ev,path,bpm=92):
    """FluidSynth through its public C API (same real GM SoundFont)."""
    rate=44100;span=64*60/bpm;tail=1.1
    lib=C.CDLL(C.util.find_library("fluidsynth"))
    def bind(name,restype,args):
        f=getattr(lib,name);f.restype=restype;f.argtypes=args;return f
    ptr=C.c_void_p;i=C.c_int;d=C.c_double;s=C.c_char_p
    settings=bind("new_fluid_settings",ptr,[])()
    setnum=bind("fluid_settings_setnum",i,[ptr,s,d]);setint=bind("fluid_settings_setint",i,[ptr,s,i])
    setnum(settings,b"synth.sample-rate",rate);setnum(settings,b"synth.gain",.7)
    setint(settings,b"synth.reverb.active",1);setint(settings,b"synth.chorus.active",0)
    synth=bind("new_fluid_synth",ptr,[ptr])(settings)
    sf=bind("fluid_synth_sfload",i,[ptr,s,i])(synth,b"/usr/share/sounds/sf2/TimGM6mb.sf2",1)
    assert sf>=0
    select=bind("fluid_synth_program_select",i,[ptr,i,i,i,i]);cc=bind("fluid_synth_cc",i,[ptr,i,i,i])
    for ch,program,pan,volume in ((0,0,64,109),(1,42,52,74),(2,0,78,81)):
        assert select(synth,ch,sf,0,program)==0
        cc(synth,ch,10,pan);cc(synth,ch,7,volume);cc(synth,ch,91,20)
    on=bind("fluid_synth_noteon",i,[ptr,i,i,i]);off=bind("fluid_synth_noteoff",i,[ptr,i,i])
    write=bind("fluid_synth_write_s16",i,[ptr,i,ptr,i,i,ptr,i,i])
    seq=[]
    for ch,t,n,duration,v in ev:
        seq.extend([(round(t*60/bpm*rate),1,ch,n,v),(round((t+duration)*60/bpm*rate),0,ch,n,0)])
    seq.sort()
    wav=path.with_suffix(".wav")
    with wave.open(str(wav),"wb") as f:
        f.setnchannels(2);f.setsampwidth(2);f.setframerate(rate)
        pos=0
        def block(to):
            nonlocal pos
            while pos<to:
                n=min(8192,to-pos);buf=(C.c_int16*(n*2))()
                assert write(synth,n,buf,0,2,buf,1,2)==0
                f.writeframesraw(bytes(buf));pos+=n
        for t,start,ch,n,v in seq:
            block(t)
            if start:on(synth,ch,n,v)
            else:off(synth,ch,n)
        block(round((span+tail)*rate))
    bind("delete_fluid_synth",None,[ptr])(synth);bind("delete_fluid_settings",None,[ptr])(settings)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(wav),"-af","loudnorm=I=-19:TP=-2:LRA=9","-c:a","libmp3lame","-b:a","192k",str(path)],check=True)
    wav.unlink()
    duration=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",str(path)],text=True))
    assert abs(duration-span-tail)<.2
    return duration

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,default=Path("phrase-score-data"));p.add_argument("--fixture",action="store_true");p.add_argument("--out",type=Path,default=Path("theme-audition"));a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=a.data if a.fixture else checkout(a.data)
    m,n=ranker(root);mel,debug=compose(m);ev=events(mel)
    assert all(y[0]>=x[0]+x[1]-1e-6 for x,y in zip(mel,mel[1:]))
    assert all(60<=p<=78 for t,d,p in mel)
    assert len(mel)>30 and mel[-1][2]==74
    audio=a.out/"theme-first-phrase-study.mp3"
    duration=render(ev,audio)
    report=dict(training_annotated_phrases=n,fixture=a.fixture,original_designed_seed=True,
                composition="Original D minor seed, predetermined tonal plan, motif-constrained candidate bank, learned ranker; not fully autonomously learned composition.",
                phrase_scores=debug,duration=duration,melody=mel,events=ev)
    (a.out/"theme-first-phrase-study.json").write_text(json.dumps(report,indent=2))
    print("AUDITION",json.dumps({k:v for k,v in report.items() if k not in ("melody","events")}),flush=True)
if __name__=="__main__":main()
