"""Conservative local editing of an already planned original piece.
Preserve every hook, phrase boundary, high point, planned leap and rhythm.
"""
import argparse,json,copy
from pathlib import Path
import numpy as np
from detail_learning import features,FEATURES
from pop_generate import load_model
from expressive_study import generate as make_theme,inspect
from pop_seed import CHORDS

HOOKS={0,2,4,16,18,20,22,24,26,28,30,31}
SCALE={0,2,4,6,7,9,11}
def note_context(m):
    return [(i,k,p,t,d,{v%12 for v in CHORDS[i][2]}|{CHORDS[i][1]%12})
            for i,b in enumerate(m) for k,(p,t,d) in enumerate(b)]
def total_score(notes,w):
    return sum(float(features(a[2],b[2],c[2],b[4],b[3]==0,b[5],a[5],c[5])@w) for a,b,c in zip(notes,notes[1:],notes[2:]))
def refine(m,w):
    out=copy.deepcopy(m);original=note_context(m);N=len(original)
    fixed=set()
    for idx,(i,k,p,t,d,cs) in enumerate(original):
        # Protect structural anchors and leaps at either side, preserve the motif identity.
        if i in HOOKS or (k==0 and i%4==0) or (k==len(m[i])-1 and i%4==3) or idx in (0,N-1):fixed.add(idx);continue
        a=original[idx-1][2];b=original[idx+1][2]
        if abs(a-p)>=5 or abs(b-p)>=5 or (d>=1.25 and (p-a)*(b-p)<0):fixed.add(idx)
    score0=total_score(original,w);changes=[]
    for idx in range(1,N-1):
        if idx in fixed:continue
        notes=note_context(out);i,k,p,t,d,cs=notes[idx]
        prev,nxt=notes[idx-1][2],notes[idx+1][2]
        base=total_score(notes,w)
        best=(0,p)
        for q in range(p-3,p+4):
            if q==p or q%12 not in SCALE|cs:continue
            if abs(q-prev)>max(4,abs(p-prev)) or abs(nxt-q)>max(4,abs(nxt-p)):continue
            # Existing harmonic anchor cannot turn into a sustained unresolved tension.
            if p%12 in cs and q%12 not in cs and (d>=.75 or t%1==0):
                if not (0<abs(nxt-q)<=2 and nxt%12 in notes[idx+1][5]):continue
            # Keep genuine passing notes and direction; avoid replacing contour with sameness.
            if (p-prev)*(nxt-p)>0 and (q-prev)*(nxt-q)<=0:continue
            if (p!=prev and q==prev) or (p!=nxt and q==nxt):continue
            trial=notes[:];trial[idx]=(i,k,q,t,d,cs)
            value=total_score(trial,w)-base-.12*abs(p-q)
            if value>best[0]+1e-9:best=(value,q)
        if best[0]>.08:
            out[i][k]=(best[1],t,d)
            changes.append(dict(bar=i+1,note=k+1,old=p,new=best[1],score_delta=best[0]))
    aft=note_context(out)
    # Explicit invariants, in addition to full form validation.
    assert all(a[3:5]==b[3:5] for a,b in zip(original,aft))
    assert all(original[idx][2]==aft[idx][2] for idx in fixed)
    inspect(out)
    return out,dict(changed_notes=len(changes),protected_notes=len(fixed),notes=N,
                    score_before=score0,score_after=total_score(aft,w),edits=changes,
                    caveat='Model score measures preference over synthetic nearby pitch alternatives, not artistic quality. Rhythm and accompaniment fixed; optional phrasing render uses separately authored dynamics.')
def main():
    p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--soundfont',type=Path);p.add_argument('--detail-model',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    model,w=load_model(a.detail_model or a.models/'detail.json','model',FEATURES)
    base,_=make_theme(a.models);out,report=refine(base,w)
    report.update(training_songs=model['train_songs'],heldout_songs=model['heldout_songs'])
    (a.out/'detail-report.json').write_text(json.dumps(report,indent=2))
    (a.out/'detail-melody.json').write_text(json.dumps(out,indent=2));print(json.dumps(report,indent=2))
    if a.soundfont:
        from pop_render import render_song
        render_song(out,a.out/'refined',a.soundfont,phrase_shape=True)
if __name__=='__main__':main()
