"""Original expressive phrase experiment, noncommercial research.
A manually specified form/contour grammar generates a new theme from alternatives,
not source-corpus notes. Whole two-bar cells recur; only their endings are adapted.
"""
from pathlib import Path
import argparse, json, random
import numpy as np
import train
from pop_generate import arrays,load_model
from pop_seed import CHORDS
import motif_learning as motif

# User preference translated into a creative hypothesis, not a learned taste model:
# asymmetric phrases, characteristic leaps, breathing spaces, delayed resolution.
# Each slot has a target pitch (or discrete alternatives), onset and length.
# Slots are confined to their bars and cannot overlap the following note.
# The exact long notes and rhythms were designed here; pitch alternatives are searched.
def n(p,t,d):return (p if isinstance(p,tuple) else (p,),t,d)

# Cell A has a pickup, upward fourth/sixth and falling answer.
# The final note of A is adapted to the harmony in each reprise.
A=[n((69,71),.5,.5),n((74,76),1,.5),n((79,78),1.5,1.5),n((76,74),3,.8)]
R=[
    [n(78,0,.75),n(76,1,.5),n(74,1.5,1.5),n(69,3.25,.5)],
    [n(76,0,1.5),n(74,2,.5),n(71,2.5,1.0)],
    [n(72,0,1.5),n(71,2,.5),n(69,2.5,1.1)],
]
# Chorus cell H uses a broad leap into a sustained offbeat peak, then answer.
H=[n((74,71),0,.75),n((81,79),.75,.5),n((83,81),1.5,1.5),n((81,79),3,.8)]
# Other notes provide explicit target contours/phrase shape and viable alternatives.
# Distinct section levels; the pre-chorus gradually grows toward the hook.
PLAN={
    6:[n(69,0,.5),n(71,.5,.5),n(72,1,1.5),n((74,72),2.75,.75)],
    7:[n(71,0,1.25),n(67,1.5,1.5)],
    8:[n(71,.5,.5),n(76,1,1.5),n(74,2.75,.5),n(76,3.25,.5)],
    9:[n((78,76),0,1.25),n(74,1.5,.5),n(71,2,1.0),n(74,3.25,.5)],
    10:[n(72,.5,.5),n(76,1,.5),n(79,1.5,1.5),n(76,3,.75)],
    11:[n(74,0,1.75),n(76,2,.5),n(79,2.5,1.25)],
    12:[n(76,.5,.5),n(81,1,1.5),n(79,2.75,.5),n(76,3.25,.5)],
    13:[n(78,0,1.25),n(74,1.5,.5),n(78,2,1.0),n(81,3.25,.5)],
    14:[n(79,0,.75),n(81,1,.5),n(83,1.5,1.5),n(79,3,.75)],
    15:[n(81,0,1.5),n(78,2,.75),n(74,3, .75)],
    17:[n(81,0,1.5),n(78,1.75,.5),n(76,2.5,.5),n(74,3,.8)],
    19:[n(78,0,1.5),n(81,1.75,.5),n(78,2.5,.5),n(74,3,.8)],
    20:[n(76,0,.75),n(79,.75,.5),n(84,1.5,1.5),n(83,3,.8)],
    21:[n(83,0,1.25),n(79,1.5,.5),n(74,2,1.25),n(79,3.5,.43)],
    22:[n(81,0,.75),n(84,.75,.5),n(88,1.5,1.5),n(84,3,.8)],
    23:[n(86,0,.75),n(84,1,.75),n(81,2,.5),n(78,2.5,1.0)],
    25:[n(81,0,1.5),n(78,1.75,.5),n(75,2.5,.5),n(78,3,.8)],
    27:[n(79,0,1.5),n(81,1.75,.5),n(79,2.5,.5),n(74,3,.8)],
    28:[n(76,0,.75),n(79,.75,.5),n(84,1.5,1.5),n(83,3,.8)],
    29:[n(81,0,1.5),n(78,1.75,.5),n(74,2.5,.5),n(72,3,.8)],
    30:[n(71,.5,.5),n(74,1,.5),n(79,1.5,1.5),n(76,3,.8)],
    31:[n(79,0,3.65)],
}
def realize(template,rng):
    return [(rng.choice(ps),t,d) for ps,t,d in template]
def adapt(cell,ending):
    return [*cell[:-1],(ending,*cell[-1][1:])]
def compose(rng):
    a=realize(A,rng)
    # No scalar maximization can remove the cell's characteristic leap.
    if not 5<=a[2][0]-a[0][0]<=10 or a[3][0]>=a[2][0]:return None
    h=realize(H,rng)
    if not 5<=h[1][0]-h[0][0]<=9 or h[2][0]<=h[1][0] or h[3][0]>=h[2][0]:return None
    out=[None]*32
    for i,template in PLAN.items():out[i]=realize(template,rng)
    out[0]=a
    out[1]=realize(R[0],rng)
    out[2]=adapt(a,76)
    out[3]=realize(R[1],rng)
    out[4]=a[:]
    out[5]=realize(R[2],rng)
    out[16]=h
    out[18]=h[:]
    out[24]=h[:]
    out[26]=adapt(h,79)
    # Small sections maintain identical cell rhythm but adapt ending and final cadence.
    return out

def inspect(m):
    if len(m)!=32 or any(not b for b in m):raise ValueError('invalid form')
    p=[];t=[];dur=[];ct=[]
    for i,b in enumerate(m):
        tones={v%12 for v in CHORDS[i][2]}|{CHORDS[i][1]%12}
        for pitch,start,d in b:
            if not 65<=pitch<=88 or start<0 or d<=0 or start+d>4.00001:raise ValueError('invalid note')
            p.append(pitch);t.append(i*4+start);dur.append(d);ct.append(pitch%12 in tones)
    p=np.array(p);t=np.array(t);dur=np.array(dur);ct=np.array(ct)
    if np.any(t[:-1]+dur[:-1]>t[1:]+1e-6):raise ValueError('overlapping notes')
    diff=np.diff(p)
    if max(abs(diff))>12:raise ValueError('large unintended jump')
    # Score sustained dissonances only if they resolve by step to the next chord tone.
    next_steps=np.r_[abs(diff)<=2,False]
    resolves=(~ct)&next_steps&np.r_[ct[1:],False]
    unresolved=(~ct)&(~resolves)&(dur>=1)
    # Do not treat every short passing tone as a flaw.
    leaps=int(np.sum(abs(diff)>=5))
    recover=int(np.sum((abs(diff[:-1])>=5)&(diff[:-1]*diff[1:]<0)&(abs(diff[1:])<=4)))
    return dict(notes=len(p),range=int(np.ptp(p)),large_leaps=leaps,leap_recoveries=recover,
                resolved_nonchord_notes=int(resolves.sum()),unresolved_sustained_nonchord=int(unresolved.sum()),
                chorus_register=float(np.median(arrays(m[16:24],16)['p'])),verse_register=float(np.median(arrays(m[:8],0)['p'])))

def generate(models,seed=388,attempts=1024):
    _,w=load_model(models/'rwc.json','ranker',train.FEATURES)
    _,mw=load_model(models/'motifs.json','model',motif.FEATURES)
    rng=random.Random(seed)
    found={}
    for _ in range(attempts):
        m=compose(rng)
        if m is None:continue
        k=repr(m)
        if k in found:continue
        try:stats=inspect(m)
        except ValueError:continue
        # Rank the full form, not single next-note probability.
        integrity=np.mean([train.vector(arrays(m[i:i+4],i))@w for i in range(0,32,4)])
        recurrence=motif.features(arrays(m[16:24],16),arrays(m[24:],24))@mw
        # Artistic design hypotheses: actual recovery and tension resolution,
        # a distinct peak register; reward controlled leaps, not leap count alone.
        art=(.18*stats['leap_recoveries']+.1*stats['resolved_nonchord_notes']
             -.6*stats['unresolved_sustained_nonchord']
             -.035*(stats['large_leaps']-15)**2
             -.06*(stats['chorus_register']-stats['verse_register']-6)**2)
        found[k]=(m,stats,float(integrity),float(recurrence),float(art))
    if not found:raise ValueError('no viable candidate')
    allc=list(found.values());base_i=np.median([c[2] for c in allc]);base_r=np.median([c[3] for c in allc])
    def key(c):
        return c[4]+.3*float(np.clip(c[2]-base_i,-1,1))+.2*float(np.clip(c[3]-base_r,-1,1))
    chosen=max(allc,key=key)
    return chosen[0],dict(seed=seed,attempts=attempts,unique_viable_candidates=len(allc),**chosen[1],
        integrity_centered=chosen[2]-base_i,recurrence_centered=chosen[3]-base_r,
        artistic_heuristic=chosen[4],combined_score=key(chosen),
        caveat='Hand-authored contour/rhythmic grammar, original generated pitches from candidate sets; artistic heuristic is a design hypothesis, not learned taste or listener evaluation.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--soundfont',type=Path);p.add_argument('--seed',type=int,default=388)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    m,r=generate(a.models,a.seed)
    (a.out/'expressive-report.json').write_text(json.dumps(r,indent=2))
    (a.out/'expressive-melody.json').write_text(json.dumps(m,indent=2))
    print(json.dumps(r,indent=2))
    if a.soundfont:
        from pop_render import render_song
        render_song(m,a.out/'expressive',a.soundfont)
if __name__=='__main__':main()
