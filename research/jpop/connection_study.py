"""Refine connecting note groups with joint pitch/rhythm context.
Original material only; research models and authored anchor grammar.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from connection_learning import feat,FEATURES
from pop_generate import load_model
from expressive_study import generate as theme
from detail_refine import refine
from detail_learning import FEATURES as DETAIL
from pop_seed import CHORDS

SCALE={0,2,4,6,7,9,11}
HOOK={0,2,4,16,18,20,22,24,26,28,30,31}
def tones(t):
    c=CHORDS[min(31,max(0,int(t//4)))]
    return {p%12 for p in c[2]}|{c[1]%12}

def as_flat(m):
    return [(int(p),i*4+float(t),float(d)) for i,b in enumerate(m) for p,t,d in b]
def as_bars(events):
    out=[[] for _ in range(32)]
    for p,t,d in events:
        i=int(t//4);out[i].append((p,t-i*4,d))
    return out

def context(x):
    p,t,d=x
    tt=round(t*4)/4;end=max(tt+.25,round((t+d)*4)/4)
    return p,tt,end-tt,tones(t),abs(tt%4)<.001

def score(events,w):
    ns=[context(x) for x in events]
    return float(np.mean([feat(a,b,c)@w for a,b,c in zip(ns,ns[1:],ns[2:])]))
def valid(events):
    if not events or any(not 65<=p<=88 or t<0 or t+d>128+.00001 or d<.22 for p,t,d in events):return False
    if any(t+d>nt+.000001 or abs(p-np_)>12 for (p,t,d),(np_,nt,nd) in zip(events,events[1:])):return False
    # Each crossing into a new chord must be a common tone or a resolving
    # suspension (next note in the new harmony and no further than a step).
    for (p,t,d),(q,u,e) in zip(events,events[1:]):
        if int(t//4)!=int((t+d-.00001)//4):
            cs=tones((int(t//4)+1)*4)
            if p%12 not in cs and not (q%12 in cs and 0<abs(q-p)<=2 and u-t-d<.3):return False
    return all(as_bars(events))

def anchored(events,i):
    p,t,d=events[i];bar=int(t//4)
    if i in (0,len(events)-1) or bar in HOOK:return True
    a,b=events[i-1],events[i+1]
    if (bar%4==3 and int(b[1]//4)!=bar) or (bar%4==0 and int(a[1]//4)!=bar):return True
    # Preserve prominent local peaks and chosen leaps.
    if abs(p-a[0])>=5 or abs(b[0]-p)>=5 or (d>=1.25 and (p-a[0])*(b[0]-p)<0):return True
    return False

def candidates(events,left,right,max_insert=2):
    for i in range(1,len(events)-1):
        p,t,d=events[i];a,at,ad=events[i-1];b,bt,bd=events[i+1]
        if not left<=t<right:continue
        if not anchored(events,i):
            for dt in (-.5,-.25,0,.25,.5):
                tt=t+dt
                if tt<max(left,at+ad)-1e-6 or tt>=min(right,bt-.22) or int(tt//4)!=int(t//4):continue
                for dd in (d,d-dt,d-.25,d+.25):
                    if dd<.23 or tt+dd>bt+1e-8 or tt+dd>right+1e-8:continue
                    qopts=[p]
                    # Joint change of rhythmic arrival and pitch to nearby chord
                    # or stepwise resolving melodic tone; preserve motion direction.
                    if dt!=0:
                        for q in range(p-2,p+3):
                            if q==p or q%12 not in SCALE|tones(tt):continue
                            if not (abs(q-a)<=4 and abs(b-q)<=4):continue
                            if (p-a)*(b-p)>0 and (q-a)*(b-q)<=0:continue
                            if q in (a,b):continue
                            if q%12 not in tones(tt) and not (0<abs(b-q)<=2 and b%12 in tones(bt)):continue
                            qopts.append(q)
                    for q in qopts:
                        if abs(tt-t)<.001 and abs(dd-d)<.001 and q==p:continue
                        # avoid erasing an established long note or breath
                        if d>=1.25 and dd<.75:continue
                        z=events[:];z[i]=(q,tt,dd)
                        yield z,dict(kind='joint' if q!=p else 'rhythm',at=t,old=events[i],new=z[i]),.04*abs(dt)+.03*abs(dd-d)+.025*abs(q-p)
        # A connecting note occupying the tail of a long note or an actual gap.
        # Preserve the anchor's start and pitch; do not insert ornaments into hook bars.
        if int(t//4) in HOOK or int(bt//4) in HOOK or max_insert<=0:continue
        if not 3<=abs(b-p)<=7 or bt-t<.9:continue
        between=[q for q in range(min(p,b)+1,max(p,b)) if q%12 in SCALE and abs(q-b)<=2 and abs(q-p)<=4]
        for u in (bt-.5,bt-.25):
            if u<t+.5 or u>=right or int(u//4)!=int(t//4):continue
            for q in between:
                nd=min(d,u-t)
                if nd<.5 or (d>=1.25 and nd<.9):continue
                z=events[:i]+[(p,t,nd),(q,u,bt-u)]+events[i+1:]
                yield z,dict(kind='passing',at=u,old=events[i],new=[(p,t,nd),(q,u,bt-u)]),.035

def connect(base,w):
    out=as_flat(base);start=out[:];edits=[]
    # One purposeful anticipation: sustain the final D of the pre-chorus
    # through the identical D at the first chorus entrance.
    for i,(a,b) in enumerate(zip(out,out[1:])):
        if a[0]==b[0] and 63<=a[1]<64 and b[1]==64 and b[1]-a[1]-a[2]<=.26:
            trial=out[:i]+[(a[0],a[1],b[1]+b[2]-a[1])]+out[i+2:]
            if valid(trial):
                out=trial;edits.append({'kind':'authored_anticipation','at':a[1],'old':[a,b],'new':trial[i]})
            break
    # Evaluate complete four-bar contexts with surrounding notes.
    # A maximum of two automatically selected edits per phrase prevents local
    # optimization from erasing the structural skeleton or ornamenting everything.
    insertions=0
    for left in range(0,128,16):
        right=left+16
        for slot in range(2):
            base_s=score(out,w);best=None;selected=None
            melodic_best=None;melodic_selected=None
            recent={e['at'] for e in edits}
            for z,edit,penalty in candidates(out,left,right,max_insert=6-insertions):
                if any(abs(edit['at']-t)<.51 for t in recent):continue
                if not valid(z):continue
                # Compare average score, rescale to ≈local-move units.
                delta=(score(z,w)-base_s)*len(out)-penalty
                if delta>.12 and (best is None or delta>best):
                    best=delta;selected=(z,edit)
                if edit['kind'] in ('joint','passing') and delta>.12 and (melodic_best is None or delta>melodic_best):
                    melodic_best=delta;melodic_selected=(z,edit)
            # Do not let the easiest rhythmic edits dominate both slots.
            # First prefer a valid, model-improving melodic/rhythmic connection.
            if slot==0 and melodic_selected is not None:
                best,selected=melodic_best,melodic_selected
            if selected is None:break
            out,edit=selected;edit['score_delta']=best;edits.append(edit)
            if edit['kind']=='passing':insertions+=1
    if not valid(out):raise ValueError('invalid phrase refinement')
    return as_bars(out),dict(original_notes=len(start),refined_notes=len(out),edits=edits,
                score_before=score(start,w),score_after=score(out,w),
                connecting_notes=insertions,cross_bar_sustains=sum(int(t//4)!=int((t+d-.00001)//4) for p,t,d in out),
                caveat='Joint context synthetic edit evaluator and authored anticipation; not listener ratings. All accompaniment unchanged.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True);p.add_argument('--connection-model',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--soundfont',type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    m,w=load_model(a.connection_model or a.models/'connection.json','model',FEATURES)
    _,dw=load_model(a.models/'detail.json','model',DETAIL)
    base,_=theme(a.models);base,_=refine(base,dw)
    mel,r=connect(base,w);r.update(train_songs=m['train_songs'],heldout_songs=m['heldout_songs'])
    (a.out/'connection-report.json').write_text(json.dumps(r,indent=2));(a.out/'connection-melody.json').write_text(json.dumps(mel,indent=2));print(json.dumps(r,indent=2))
    if a.soundfont:
        from pop_render import render_song
        render_song(mel,a.out/'connected',a.soundfont,phrase_shape=True)
if __name__=='__main__':main()
