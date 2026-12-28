#!/usr/bin/env python3
"""Trial 10: linked phrase functions and motif recurrence over eight bars.
Experimental features are proxies, not a validated perceptual tension model.
"""
import argparse, collections, copy, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from phrase_lm import extract, split, signature, PhraseLM, sample, phrase_stats, bar_ticks, density, features
from meter_lm import METERS, BITS, diagnostics, render
from regular_phrase import validate_plan, mark_midi
from itertools import combinations
from composer_ai import ROOT

def pcset(s):
    return sum(1<<p for p in {int(n)%12 for n in s if n>=0})

def triad(s):
    if min(s)<0:return None
    root=int(s[0])%12
    pcs={int(n)%12 for n in s}
    for third in (3,4):
        if pcs=={root,(root+third)%12,(root+7)%12}:return (root,third)
    return None

def collision(s):
    # Simple interval-class count. Not acoustic roughness or a human tension score.
    return sum((int(s[j])-int(s[i]))%12 in (1,2,6,10,11) or
               (i==0 and (int(s[j])-int(s[i]))%12==5)
               for i in range(4) for j in range(i+1,4) if min(s[i],s[j])>=0)

def tonal(s,mode):
    target=(0,3 if mode else 4,7)
    def dist(p,q):
        d=(7*(p-q))%12
        return min(d,12-d)
    return sum(min(dist(int(n)%12,q) for q in target) for n in s if n>=0)/max(1,sum(n>=0 for n in s))

def profile(x,mode):
    # Coarse quarter-phrase features only; no source pitch sequences.
    parts=np.array_split(x,4)
    base=float(np.mean(x[:max(1,len(x)//8),3]))
    return np.array([[np.mean([collision(s) for s in p]),np.mean([tonal(s,mode) for s in p]),
                      round((float(np.mean(p[:,3]))-base)/2)*2] for p in parts])

class Harmony:
    def __init__(self,works,states):
        self.count=collections.defaultdict(collections.Counter)
        self.transition=collections.defaultdict(collections.Counter)
        self.states=np.array(states,dtype=int)
        self.ids=np.array([pcset(s) for s in self.states])
        self.collision=torch.tensor([collision(s) for s in self.states],dtype=torch.float32)
        self.tonal=torch.tensor([[tonal(s,m) for s in self.states] for m in (0,1)],dtype=torch.float32)
        self.triads=[triad(s) for s in self.states]
        self.cache={}
        for _,mid,mode,ps in works:
            for p in ps:
                x=p["x"];o=p["o"];bt=bar_ticks(mid)
                for t,s in enumerate(x):
                    phase=(p["phase"]+t)%bt
                    strength=0 if phase==0 else 1 if phase%4==0 else 2
                    section=min(3,t*4//len(x))
                    pc=pcset(s)
                    self.count[mode,strength,section][pc]+=1
                    if t and pc!=pcset(x[t-1]):
                        self.transition[mode,pcset(x[t-1])][pc]+=1
    def prior(self,mode,strength,section,prev):
        key=(mode,strength,section,prev)
        if key not in self.cache:
            a=self.count[mode,strength,section]
            b=self.transition[mode,prev]
            # Frequency and chord-change prior with smoothing; repeated
            # harmonies are not treated as unobserved chord changes.
            local=np.array([a[int(p)] for p in self.ids],dtype=float)
            trans=np.array([b[int(p)] for p in self.ids],dtype=float)
            l=np.log1p(local);l-=l.max()
            q=np.log1p(trans);q-=q.max()
            q[self.ids==prev]=0
            self.cache[key]=torch.tensor(.35*l+.35*q,dtype=torch.float32)
        return self.cache[key]

def motion_cost(states,old,older=None):
    """Soft chorale-style costs, not universal bans. Ignore silent pairs."""
    a=torch.as_tensor(old);d=states-a
    valid=(states>=0)&(a>=0)
    cost=torch.zeros(len(states))
    for i,j in combinations(range(4),2):
        ok=valid[:,i]&valid[:,j]
        both=(d[:,i]*d[:,j]>0)&ok
        prev=int(a[j]-a[i])%12
        now=(states[:,j]-states[:,i])%12
        if prev in (0,7):cost+=1.8*(both&(now==prev)).float()
        # Contrary motion in outer voices and shared notes preferred softly.
        if i==0 and j==3:cost-=.18*((d[:,i]*d[:,j]<0)&ok).float()
        cost+=.8*((states[:,i]>states[:,j])&(states[:,i]>=0)&(states[:,j]>=0)).float()
        if prev in (1,2,6,10,11) or (i==0 and prev==5):
            changed=(d[:,i]!=0)|(d[:,j]!=0)
            step=((d[:,i].abs()<=2)&(d[:,i]!=0))|((d[:,j].abs()<=2)&(d[:,j]!=0))
            cost+=.65*(ok&changed&~step).float()
    cost+=.10*(d.abs().sub(5).clamp_min(0)*valid).sum(1)
    # Penalize a second leap in the same direction after a large leap
    # in upper voices, using previous distinct notes.
    if older is not None:
        b=torch.as_tensor(older)
        last=a-b
        cost+=.45*((last[None,1:].abs()>4)&(d[:,1:].abs()>2)&
                    (last[None,1:]*d[:,1:]>0)&valid[:,1:]&(b[None,1:]>=0)).sum(1)
    return cost

def register_profile(x):
    # Quantiles and coarse relative contour, not a source note sequence.
    high=np.quantile(x, .90,axis=0);low=np.quantile(x,.10,axis=0)
    center=np.median(x,axis=0)
    end=x[-1].astype(float)
    # Absolute register matters after tonic normalization; final tendency is
    # relative to the interior of the phrase rather than an obligatory descent.
    return dict(low=low.tolist(),high=high.tolist(),center=center.tolist(),
                end=end.tolist(),end_rank=((end-low)/np.maximum(1,high-low)).clip(0,1).tolist())

def make_plan(works,mid,mode,seed):
    # Preserve meter, eight-bar duration and whole human rhythm patterns.
    # Only accept a rhythm with a coordinated final attack into a held
    # root-position triad, allowing an explicit feasible ending constraint.
    bt=bar_ticks(mid);n=2 if mid==0 else 4
    pool=[]
    for _,m,k,ps in works:
        if m!=mid or k!=mode:continue
        for p in ps:
            x,o=p["x"],p["o"]
            if p["phase"] or len(o)!=n*bt or np.any(x[:,3]<0):continue
            last=np.flatnonzero(o.any(axis=1))
            end=triad(x[-1])
            if not len(last) or not o[last[-1]].all() or end is None:continue
            # exclude endings consisting of only an instantaneous attack
            if len(o)-last[-1]<4:continue
            pool.append((p,end,int(last[-1])))
    tonic=[q for q in pool if q[1][0]==0]
    if not pool or not tonic:raise ValueError("insufficient cadence-compatible phrases")
    rng=random.Random(seed);plan=[];pd=None
    for j in range(8//n):
        choices=tonic if j==8//n-1 else pool
        near=[q for q in choices if pd is None or abs(density(q[0]["o"])-pd)<=1]
        p,end,arrival=rng.choice(near or choices)
        pd=density(p["o"])
        plan.append(dict(phase=0,o=p["o"].copy(),density=pd,goal=end,arrival=arrival,
                         profile=profile(p["x"],mode),register=register_profile(p["x"])))
    validate_plan(plan,mid,n)
    return plan

def cadence_plan(plan,mode,states):
    """Plan ii-(or ii6)-V7-I only at the final cadence of this chorale trial.
    Choose guide-tone F-F-E/Eb or alternate D-D-C if V7 voicing unavailable.
    All harmonic anchors are full attacks on quarter-note beats.
    """
    p=plan[-1];arrival=p["arrival"];o=p["o"]
    if arrival%4:raise ValueError("cadence arrival not on beat")
    points=[t for t in range(0,arrival,4) if o[t].all() and arrival-t>=4]
    if len(points)<2:raise ValueError("not enough coordinated cadence attacks")
    v=points[-1]
    ii=next((t for t in reversed(points[:-1]) if v-t>=4),None)
    if ii is None:raise ValueError("no predominant attack")
    pcs=states.remainder(12);sound=(states>=0).all(-1)
    def exact(tones,basses):
        allowed=torch.tensor(tones)
        return sound & torch.isin(pcs,allowed).all(-1) & torch.stack([(pcs==n).any(-1) for n in tones]).all(0) & torch.isin(pcs[:,0],torch.tensor(basses))
    predominant=exact([2,5,8 if mode else 9],[2,5])
    dominant=exact([7,11,5,2],[7]) | exact([7,11,5],[7])
    third=p["goal"][1]
    tonic=exact([0,third,7],[0])
    # Select an actual feasible guide-tone line in the learned vocabulary.
    # D-D-C is a chord-tone alternative, not the seventh-resolution test.
    for targets in ((5,5,third),(2,2,0),(5,11,0)):
        masks=[m&(pcs[:,3]==pc) for m,pc in zip((predominant,dominant,tonic),targets)]
        if all(z.any() for z in masks):
            return dict(ticks=[ii,v,arrival],targets=list(targets),masks=masks,mode=mode,third=third,
                        tones=[[2,5,8 if mode else 9],[7,11,2,5],[0,third,7]])
    raise ValueError("no cadence target voicings")

def note_class(a,b,c):
    # Local melodic classification, called only for non-chord tones.
    d=b-a;e=c-b
    if 0<abs(d)<=2 and 0<abs(e)<=2:
        if d*e>0:return "passing"
        if a==c:return "neighbor"
    if 0<abs(e)<=2:return "step_approach"
    return "other"

def cadence_stats(x,o,plan,cp):
    off=len(x)-len(plan[-1]["o"]);s=x[off:];att=o[off:];ts=cp["ticks"]
    anchors=[]
    for j,t in enumerate(ts):
        pitch=s[t].tolist();pcs={n%12 for n in pitch if n>=0}
        want=set(cp["tones"][j])
        bass_ok=pitch[0]%12 in ([2,5] if j==0 else [7] if j==1 else [0])
        chord_ok=bass_ok and pcs==want
        if j==1:chord_ok=bass_ok and {7,11,5}<=pcs<=want
        anchors.append(dict(tick=t,pitches=pitch,chord_ok=chord_ok,target_ok=pitch[3]%12==cp["targets"][j]))
    notes=[(t,int(s[t,3])) for t in range(len(s)) if att[t,3] and s[t,3]>=0]
    counts=collections.Counter()
    for (ta,a),(tb,b),(tc,c) in zip(notes,notes[1:],notes[2:]):
        if not ts[0]<=tb<ts[-1]:continue
        j=1 if tb>=ts[1] else 0
        if b%12 in cp["tones"][j]:counts["chord_tone"]+=1
        elif a%12 in cp["tones"][j] and c%12 in cp["tones"][j]:
            counts[note_class(a,b,c)]+=1
        elif tc in ts and c%12==cp["targets"][ts.index(tc)] and 0<abs(c-b)<=2:
            counts["target_approach"]+=1
        else:counts["unclassified"]+=1
    return dict(anchors=anchors,all_chords=all(a["chord_ok"] for a in anchors),
                all_targets=all(a["target_ok"] for a in anchors),ornaments=dict(counts),
                seventh_to_third=bool(s[ts[1],3]%12==5 and s[ts[2],3]%12==cp["third"] and
                                  s[ts[2],3]-s[ts[1],3]==cp["third"]-5))

def linked_plans(plan,mid):
    """Pairwise controlled experiment: both variants share the same rhythms.
    Opening bar of the second four-bar group repeats the opening rhythm.
    The hierarchical variant additionally plans distinct group destinations.
    """
    bt=bar_ticks(mid);base=copy.deepcopy(plan)
    k=len(base)//2
    if k<1 or sum(len(q["o"]) for q in base[:k])!=4*bt:
        raise ValueError("expected two four-bar groups")
    if base[k]["arrival"]<bt:
        raise ValueError("recurrence would overlap final cadence")
    base[k]["o"][:bt]=base[0]["o"][:bt].copy()
    base[k]["density"]=density(base[k]["o"])
    linked=copy.deepcopy(base)
    linked[k-1]["goal"]=(7,4)
    # Avoid treating the reference endpoint register as a chord template.
    # Existing soft register targets remain, while this endpoint is V.
    if k==2:
        linked[k]["goal"]=linked[0]["goal"]
    return base,linked

def form_stats(x,o,mid):
    bt=bar_ticks(mid);half=4*bt
    a=x[:bt,3];b=x[half:half+bt,3]
    idx=np.flatnonzero(o[:bt,3]&o[half:half+bt,3])
    if len(idx)<2:
        sim=None;err=None
    else:
        aa=a[idx]-a[idx[0]];bb=b[idx]-b[idx[0]]
        sim=float(np.mean(np.diff(aa)==np.diff(bb)))
        err=float(np.mean(np.abs(aa-bb)))
    return dict(midpoint_triad=triad(x[half-1]),final_triad=triad(x[-1]),
                question_answer=bool(triad(x[half-1])==(7,4) and triad(x[-1]) is not None and triad(x[-1])[0]==0),
                motif_attacks=int(len(idx)),motif_interval_match=sim,motif_relative_error=err,
                half1_range=int(x[:half,3].max()-x[:half,3].min()),
                half2_range=int(x[half:,3].max()-x[half:,3].min()),
                midpoint_to_end=int(x[-1,3]-x[half-1,3]))

@torch.inference_mode()
def guided(model,harm,plan,mid,mode,seed,counterpoint=False,functional=None,linked=False):
    model.eval();rng=torch.Generator().manual_seed(seed)
    o=np.concatenate([p["o"] for p in plan]).copy();o[0]=True
    f=np.concatenate([features(p,mid) for p in plan]);f[0,6]=15
    prev=torch.full((1,1,4),-1,dtype=torch.long);pm=torch.zeros(1,1,dtype=torch.long)
    age=torch.zeros(1,1,4,dtype=torch.long);hidden=None;xs=[];offset=0;bt=bar_ticks(mid)
    older=np.full(4,-1); peak=-1; global_center=None
    motif_shift=None; half=4*bt
    for p in plan:
        base=None;phrase_peak=-1;length=len(p["o"])
        reg=p["register"]; lo=torch.tensor(reg["low"]);hi=torch.tensor(reg["high"]);end=torch.tensor(reg["end"])
        final_phrase=offset+length==len(o)
        endpoint=torch.tensor([v==p["goal"] for v in harm.triads],dtype=torch.bool)
        if not endpoint.any():raise ValueError("ending absent from vocabulary")
        for local in range(length):
            t=offset+local;mask=int(o[t]@BITS);m=torch.tensor([mask])
            z,hidden=model.context(prev,pm,age,torch.tensor(f[t:t+1])[None],torch.tensor([mid]),torch.tensor([mode]),hidden)
            if t and not mask:new=prev[0,0]
            else:
                logits,_=model.scores(z[0],prev[0],m,torch.tensor([t==0]))
                logits=logits[0].clone()
                sec=min(3,local*4//length)
                c,ton,cont=p["profile"][sec]
                phase=t%bt;strength=0 if phase==0 else 1 if phase%4==0 else 2
                old=prev[0,0].numpy()
                logits+=harm.prior(mode,strength,sec,pcset(old))
                # Allow tension but penalize excess over the observed coarse
                # phrase contour; stronger penalty at metrical anchors.
                logits-= (.85 if strength<2 else .45)*torch.relu(harm.collision-float(c))
                logits-= .35*(harm.tonal[mode]-float(ton)).abs()
                if base is not None:
                    logits-=.18*(model.states[:,3].float()-base-float(cont)).abs()
                if t:
                    # Avoid prolonged identical dissonant pitch pairs; don't
                    # ban passing tones, suspensions or sevenths categorically.
                    for i in range(4):
                        for j in range(i+1,4):
                            if min(old[i],old[j])<0:continue
                            interval=(int(old[j])-int(old[i]))%12
                            if interval in (1,2,6,10,11) or (i==0 and interval==5):
                                same=(model.states[:,i]==int(old[i]))&(model.states[:,j]==int(old[j]))
                                logits-=.35*same.float()
                if counterpoint:
                    states=model.states.float()
                    # Corpus-derived tessitura. Soft bounds retain room for expressive leaps.
                    logits-=.13*(torch.relu(lo-states)+torch.relu(states-hi)).sum(1)
                    if t:logits-=motion_cost(model.states,old,older)
                    if global_center is not None:
                        logits-=.10*torch.relu(states[:,3]-global_center-7)
                    if local>=length//2:
                        progress=(local-length//2)/max(1,length-length//2)
                        # Gradually target the endpoint register in all voices,
                        # not just the endpoint pitch classes.
                        logits-=progress*.20*(states-end).abs().sum(1)
                        if phrase_peak>=0:
                            logits-=progress*.40*torch.relu(states[:,3]-phrase_peak+1)
                    if local==p["arrival"]:
                        logits-=.38*(states-end).abs().sum(1)
                        if final_phrase:
                            # Prefer a genuine descending or level closing contour,
                            # but allow the ascending leading-tone-to-tonic step.
                            if peak>=0:logits-=.65*torch.relu(states[:,3]-peak+2)
                            if old[3]>=0:
                                ascent=states[:,3]-int(old[3])
                                leading=(int(old[3])%12==11)&(states[:,3].remainder(12)==0)&(ascent==1)
                                logits-=.8*torch.relu(ascent-1)*(~leading).float()
                            # If the previous soprano is a leading tone, reward
                            # its ordinary stepwise resolution, not blind descent.
                            if int(old[3])%12==11:logits+=.8*((states[:,3]-int(old[3]))==1).float()
                if linked:
                    # Recurrence is based on THIS generated opening, not a copied corpus melody.
                    # Reuse its relative intervals; soft scoring allows reharmonization/variation.
                    if half<=t<half+bt:
                        ref=int(xs[t-half][3])
                        if ref>=0:
                            if motif_shift is None:
                                logits-=.45*(model.states[:,3].float()-ref).abs()
                            else:
                                target=ref+motif_shift
                                logits-=1.6*(model.states[:,3].float()-target).abs()
                    # Larger-scale continuity: don't treat every local cadence
                    # as a full stop; bias toward the next group's destination
                    # without replacing the local voice-leading model.
                    if half-bt<=t<half:
                        logits-=.20*(harm.tonal[mode]-float(tonal([43,55,59,62],mode))).abs()
                if functional is not None and final_phrase:
                    ts=functional["ticks"];pc=model.states[:,3].remainder(12)
                    if local in ts:
                        j=ts.index(local)
                        logits[~functional["masks"][j]]=-torch.inf
                        if j and old[3]>=0:
                            logits-=.35*(model.states[:,3]-int(old[3])).abs()
                        # prefer the seventh-to-third register, not just pitch class
                        if j==2 and functional["targets"][1]==5:
                            anchor_pitch=xs[offset+ts[1]][3]
                            logits-=1.0*(model.states[:,3]-(int(anchor_pitch)+functional["third"]-5)).abs()
                    elif ts[0]<=local<ts[-1]:
                        j=1 if local>=ts[1] else 0
                        chord=torch.isin(pc,torch.tensor(functional["tones"][j]))
                        # Treat weak-beat non-chord notes as possible connectors,
                        # not automatically as errors; anchor harmony is a plan.
                        if phase%4==0:logits-=.7*(~chord).float()
                        nxt=next(tn for tn in ts if tn>local)
                        if mask&8:
                            # Look ahead to the next target; near the target
                            # prefer a step or a held common pitch. No mandatory ornament.
                            target=functional["targets"][ts.index(nxt)]
                            dist=(pc-target).remainder(12)
                            dist=torch.minimum(dist,12-dist).float()
                            if not p["o"][local+1:nxt,3].any():
                                logits-=.8*torch.relu(dist-2)
                                if old[3]>=0:
                                    step=(model.states[:,3]-int(old[3])).abs()
                                    logits+=.25*((~chord)&(dist>0)&(dist<=2)&(step<=2)&(step>0)).float()
                if local==p["arrival"]:
                    logits[~endpoint]=-torch.inf
                v,idx=logits.topk(min(12,len(logits)))
                if not torch.isfinite(v[0]):raise ValueError("no legal guided sonority")
                new=model.states[idx[torch.multinomial((v/.9).softmax(0),1,generator=rng)].item()]
            if linked and t==half and new[3]>=0 and xs[0][3]>=0:motif_shift=int(new[3])-int(xs[0][3])
            if base is None and new[3]>=0:base=float(new[3])
            if new[3]>=0:
                phrase_peak=max(phrase_peak,int(new[3]))
                peak=max(peak,int(new[3]))
                if global_center is None:global_center=float(new[3])
            old_pitch=prev[0,0].numpy().copy()
            new_pitch=new.numpy().copy()
            changed=old_pitch!=new_pitch
            older[changed]=old_pitch[changed]
            xs.append(new_pitch);prev=new.view(1,1,4);pm=m.view(1,1)
            age=torch.where(torch.tensor(o[t]).view(1,1,4),torch.zeros_like(age),age+1).clamp_max(64)
        offset+=length
    return np.array(xs),o

def counterpoint_stats(x):
    parallel=0;contrary=0;similar=0;cross=0
    for old,new in zip(x,x[1:]):
        d=new-old
        if np.all(old[[0,3]]>=0) and np.all(new[[0,3]]>=0):
            contrary+=int(d[0]*d[3]<0);similar+=int(d[0]*d[3]>0)
        for i,j in combinations(range(4),2):
            if min(old[i],old[j],new[i],new[j])<0:continue
            interval=int(old[j]-old[i])%12
            if interval in (0,7) and int(new[j]-new[i])%12==interval and d[i]*d[j]>0:parallel+=1
        cross+=int(np.sum((new[:-1]>new[1:])&(new[:-1]>=0)&(new[1:]>=0)))
    lead=x[:,3]
    return dict(parallel_perfect=parallel,outer_contrary=contrary,outer_similar=similar,
                crossing_frames=cross,final_pitch=int(lead[-1]),peak_to_end=int(lead.max()-lead[-1]),
                end_minus_start=int(lead[-1]-lead[0]),
                final_quarter_minus_middle=float(lead[-max(1,len(lead)//4):].mean()-lead[len(lead)//4:3*len(lead)//4].mean()))

def measure(x,plan,mode):
    off=0;rows=[]
    for p in plan:
        n=len(p["o"]);s=x[off:off+n];off+=n
        prof=profile(s,mode)
        rows.append(dict(target_profile=p["profile"].tolist(),actual_profile=prof.tolist(),
                         mean_collision=float(np.mean([collision(z) for z in s])),
                         end_collision=collision(s[-1]),end_triad=triad(s[-1]),
                         goal=p["goal"],target_met=triad(s[-1])==p["goal"],
                         soprano_range=int(s[:,3].max()-s[:,3].min()),
                         peak_to_end=int(s[:,3].max()-s[-1,3]),register_target=p["register"],counterpoint=counterpoint_stats(s)))
    return rows

def self_test():
    assert triad([48,55,60,64])==(0,4)
    assert collision([48,55,60,64])==0
    assert collision([48,49,54,60])>0
    assert profile(np.tile([48,55,60,64],(16,1)),0).shape==(4,3)
    a=torch.tensor([[50,57,62,65],[50,55,60,65]])
    old=np.array([48,55,60,64])
    assert motion_cost(a,old)[0]>motion_cost(a,old)[1]
    assert note_class(60,62,64)=="passing"
    assert note_class(60,61,60)=="neighbor"
    assert note_class(60,65,64)=="step_approach"
    # Regression: serialize actual NumPy-based cadence diagnostics (both branches).
    x=np.repeat(np.array([[50,53,57,65],[43,59,62,65],[48,55,60,64]],dtype=np.int64),4,axis=0)
    o=np.zeros_like(x,dtype=bool);o[::4]=True
    cp=dict(ticks=[0,4,8],targets=[5,5,4],third=4,tones=[[2,5,9],[7,11,2,5],[0,4,7]])
    plan=[dict(o=o)]
    result=cadence_stats(x,o,plan,cp)
    assert result["all_chords"] and result["all_targets"] and result["seventh_to_third"] is True
    assert json.loads(json.dumps(result))==result
    x[-4:,3]=67
    result=cadence_stats(x,o,plan,cp)
    assert result["seventh_to_third"] is False
    assert json.loads(json.dumps(result))==result
    # Regression: the midpoint and final endpoint are distinct,
    # with repeated opening rhythm and valid eight-bar boundaries.
    p=dict(o=np.ones((32,4),dtype=bool),arrival=24,goal=(0,4))
    b,h=linked_plans([copy.deepcopy(p) for _ in range(4)],0)
    assert h[1]["goal"]==(7,4) and h[-1]["goal"]==(0,4)
    assert b[1]["goal"]==(0,4) and np.array_equal(b[0]["o"][:16],b[2]["o"][:16])
    xx=np.tile([48,55,60,64],(128,1));xx[63]=[43,55,59,62]
    oo=np.ones_like(xx,dtype=bool)
    assert form_stats(xx,oo,0)["question_answer"]
    assert form_stats(xx,oo,0)["motif_interval_match"]==1.
    json.dumps(form_stats(xx,oo,0))
    print("PASS: local cadence, JSON and hierarchical form regression",flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("form-audition"))
    p.add_argument("--seed",type=int,default=20261216);a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(a.seed);self_test()
    ck=torch.load(a.previous/"model.pt",map_location="cpu",weights_only=False)
    old=json.loads((a.previous/"training.json").read_text())
    data,_=extract();tr,va=split(data)
    if [w[0] for w in tr]!=old["train_works"] or [w[0] for w in va]!=old["validation_works"]:raise ValueError("split mismatch")
    states=sorted({tuple(z) for _,_,_,ps in tr for p in ps for z in p["x"]})
    if states!=ck["states"]:raise ValueError("vocabulary mismatch")
    model=PhraseLM(states);model.load_state_dict(ck["state"]);model.eval()
    harmony=Harmony(tr,states)
    signatures={signature(p["x"]) for _,_,_,ps in data for p in ps}
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    tracks=[];reject=[]
    for mid in (0,1):
        for j in range(3):
            for attempt in range(8):
                seed=a.seed+mid*1000+j*10+attempt
                mode=j%2
                try:
                    base,linked_plan=linked_plans(make_plan(tr,mid,mode,seed),mid)
                    cp=cadence_plan(base,mode,model.states)
                    # Final functional anchors take precedence over recurrence.
                    if len(base)==2 and cp["ticks"][0]<bar_ticks(mid):
                        raise ValueError("motif overlaps final functional anchors")
                    pair=[]
                    for label,plan,use_form in (("previous",base,False),("hierarchy",linked_plan,True)):
                        fn=lambda:guided(model,harmony,plan,mid,mode,seed,True,cp,use_form)
                        x,o=fn();d=diagnostics(x,o,mid)
                        if d["soprano_notes"]<8 or d["distinct_sonorities"]<5 or np.any(x[:,3]<0):raise ValueError("static or silent lead")
                        off=0
                        for q in plan:
                            n=len(q["o"])
                            if signature(x[off:off+n]) in signatures:raise ValueError("exact source melody phrase")
                            off+=n
                        stats=measure(x,plan,mode)
                        if not all(s["target_met"] for s in stats):raise ValueError("cadence mismatch")
                        cs=cadence_stats(x,o,plan,cp)
                        if not (cs["all_chords"] and cs["all_targets"]):raise ValueError("functional anchor mismatch")
                        fs=form_stats(x,o,mid)
                        if use_form and not fs["question_answer"]:raise ValueError("hierarchical destination mismatch")
                        pair.append((label,x,o,stats,plan,fs))
                    for label,x,o,stats,plan,fs in pair:
                        ident=f"{'4-4' if mid==0 else '3-4'}_pair{j+1:02d}_{label}"
                        row=render(x,o,mid,ident,a.out)
                        mark_midi(a.out/row["midi"],mid,2 if mid==0 else 4)
                        row.update(model="PhraseLM/"+label,seed=seed,mode=mode,tension=stats,
                                   phrases=phrase_stats(x,o,plan,mid),pair=f"{mid}:{seed}",counterpoint=counterpoint_stats(x),cadence=cadence_stats(x,o,plan,cp),form=fs)
                        tracks.append(row)
                        print("VALID",mid,seed,label,json.dumps(fs),flush=True)
                    break
                except (ValueError,RuntimeError) as e:
                    reject.append(dict(mid=mid,seed=seed,error=str(e)));print("REJECT",mid,seed,str(e),flush=True)
    if not tracks:raise RuntimeError("no pairs")
    random.Random(a.seed).shuffle(tracks)
    payload=dict(version=1,batch="form-"+str(a.seed),tracks=tracks,rejected=reject,source="frozen Trial 5 checkpoint")
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8")
    html=html.replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    html=html.replace('["groove","グルーヴ感"]','["motif","動機の反復・変形"]').replace('["genre","ジャンルらしさ"]','["form","4小節・8小節の方向性"]').replace('["arrangement","伴奏・編曲"]','["relation","フレーズ同士のつながり"]')
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("Valid candidates:",len(tracks),"rejected:",len(reject),flush=True)
if __name__=="__main__":main()
