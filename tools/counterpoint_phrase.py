#!/usr/bin/env python3
"""Trial 8: frozen PhraseLM + contrapuntal motion and register-aware closure.
Experimental features are proxies, not a validated perceptual tension model.
"""
import argparse, collections, hashlib, json, random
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

@torch.inference_mode()
def guided(model,harm,plan,mid,mode,seed,counterpoint=False):
    model.eval();rng=torch.Generator().manual_seed(seed)
    o=np.concatenate([p["o"] for p in plan]).copy();o[0]=True
    f=np.concatenate([features(p,mid) for p in plan]);f[0,6]=15
    prev=torch.full((1,1,4),-1,dtype=torch.long);pm=torch.zeros(1,1,dtype=torch.long)
    age=torch.zeros(1,1,4,dtype=torch.long);hidden=None;xs=[];offset=0;bt=bar_ticks(mid)
    older=np.full(4,-1); peak=-1; global_center=None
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
                if local==p["arrival"]:
                    logits[~endpoint]=-torch.inf
                v,idx=logits.topk(min(12,len(logits)))
                if not torch.isfinite(v[0]):raise ValueError("no legal guided sonority")
                new=model.states[idx[torch.multinomial((v/.9).softmax(0),1,generator=rng)].item()]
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
    print("PASS: chord features and parallel-motion cost",flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("counterpoint-audition"))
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
                    plan=make_plan(tr,mid,mode,seed)
                    pair=[]
                    for label,fn in (("previous",lambda:guided(model,harmony,plan,mid,mode,seed)),
                                     ("counterpoint",lambda:guided(model,harmony,plan,mid,mode,seed,True))):
                        x,o=fn();d=diagnostics(x,o,mid)
                        if d["soprano_notes"]<8 or d["distinct_sonorities"]<5 or np.any(x[:,3]<0):raise ValueError("static or silent lead")
                        off=0
                        for q in plan:
                            n=len(q["o"])
                            if signature(x[off:off+n]) in signatures:raise ValueError("exact source melody phrase")
                            off+=n
                        stats=measure(x,plan,mode)
                        if not all(s["target_met"] for s in stats):raise ValueError("cadence mismatch")
                        pair.append((label,x,o,stats))
                    for label,x,o,stats in pair:
                        ident=hashlib.sha256(f"counterpoint:{mid}:{seed}:{label}".encode()).hexdigest()[:16]
                        row=render(x,o,mid,ident,a.out)
                        mark_midi(a.out/row["midi"],mid,2 if mid==0 else 4)
                        row.update(model="PhraseLM/"+label,seed=seed,mode=mode,tension=stats,
                                   phrases=phrase_stats(x,o,plan,mid),pair=f"{mid}:{seed}",counterpoint=counterpoint_stats(x))
                        tracks.append(row)
                        print("VALID",mid,seed,label,json.dumps(counterpoint_stats(x)),flush=True)
                    break
                except (ValueError,RuntimeError) as e:
                    reject.append(dict(mid=mid,seed=seed,error=str(e)));print("REJECT",mid,seed,str(e),flush=True)
    if not tracks:raise RuntimeError("no pairs")
    random.Random(a.seed).shuffle(tracks)
    payload=dict(version=1,batch="counterpoint-"+str(a.seed),tracks=tracks,rejected=reject,source="frozen Trial 5 checkpoint")
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8")
    html=html.replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    html=html.replace('["groove","グルーヴ感"]','["register","旋律の音域・山と谷"]').replace('["genre","ジャンルらしさ"]','["closure","終結時の音域と落ち着き"]').replace('["arrangement","伴奏・編曲"]','["vertical","対位法・各声部のつながり"]')
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("Valid candidates:",len(tracks),"rejected:",len(reject),flush=True)
if __name__=="__main__":main()
