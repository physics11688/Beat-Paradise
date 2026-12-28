"""Learn local pitch-context ranking on subtle alternate-note probes.
Research only. Alternatives can be valid melodies, so pair accuracy is
not a correctness or aesthetic measure.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from train import extract,signature
FEATURES=('chord_tone','accent_chord_tone','duration_chord_tone','incoming_abs','outgoing_abs',
          'incoming_step','outgoing_step','incoming_leap','outgoing_leap','same_pitch_before',
          'same_pitch_after','turn','passing','neighbor','resolved_tension','approached_tension',
          'leap_recovery','chromatic_in','chromatic_out','accent_tension','isolated_register',
          'distance_to_chord','harmonic_change_into','harmonic_change_out')

def features(prev,p,nxt,d,accent,tones,prevtones,nexttones):
    a=p-prev;b=nxt-p
    pc=p%12;ch=pc in tones;ch0=prev%12 in prevtones;ch1=nxt%12 in nexttones
    step0=0<abs(a)<=2;step1=0<abs(b)<=2
    return np.array([ch,accent*ch,min(d,2)*ch,abs(a),abs(b),step0,step1,abs(a)>=5,abs(b)>=5,
        a==0,b==0,a*b<0,not ch and ch0 and ch1 and step0 and step1 and a*b>0,
        not ch and ch0 and ch1 and step0 and step1 and prev==nxt,
        not ch and ch1 and step1,not ch and ch0 and step0,
        abs(a)>=5 and step1 and a*b<0,abs(a)==1,abs(b)==1,accent and not ch,
        abs(p-(prev+nxt)/2),min(min((pc-x)%12,(x-pc)%12) for x in tones),
        ch and prevtones!=tones and not (pc in prevtones),
        ch and nexttones!=tones and not (pc in nexttones)],dtype=float)

def row(w,k,p):
    tones=w['tones']
    if any(not tones[i] for i in (k-1,k,k+1)):return None
    return features(int(w['p'][k-1]),int(p),int(w['p'][k+1]),float(w['d'][k]),bool(w['strong'][k]),tones[k],tones[k-1],tones[k+1])

def samples(ws,seed):
    rng=np.random.default_rng(seed);diff=[];typ=[]
    for w in ws:
        for k in range(1,len(w['p'])-1):
            p=int(w['p'][k]);f=row(w,k,p)
            if f is None:continue
            # Nearby pitch substitutions, including alternatives that have identical
            # chord membership. No shuffled phrase or random octaves in these probes.
            opts=[p+q for q in (-4,-3,-2,-1,1,2,3,4)]
            same=[q for q in opts if (q%12 in w['tones'][k])==(p%12 in w['tones'][k])]
            other=[q for q in opts if q not in same]
            for kind,options in [('same_chord_membership',same),('changed_chord_membership',other)]:
                if not options:continue
                q=int(rng.choice(options));g=row(w,k,q)
                if np.allclose(f,g):continue
                diff.append(f-g);typ.append(kind)
    return np.asarray(diff),np.asarray(typ)

def fit(data):
    artists=sorted({w['artist'] for w in data},key=lambda s:hashlib.sha256(s.encode()).hexdigest())
    if len(artists)<3:raise ValueError('need >=3 artists')
    held=set(artists[:max(1,len(artists)//5)])
    tr=[w for w in data if w['artist'] not in held]
    sig={signature(w) for w in tr}
    te=[w for w in data if w['artist'] in held and signature(w) not in sig]
    X,_=samples(tr,712);Y,T=samples(te,713)
    if not len(X) or not len(Y):raise ValueError('no pairs')
    scale=np.maximum(X.std(axis=0),.05);Z=X/scale
    w=np.zeros(Z.shape[1])
    for _ in range(350):
        w-=.15*(-(Z.T@(1/(1+np.exp(np.clip(Z@w,-40,40)))))/len(Z)+.03*w)
    score=Y/scale@w
    def metrics(s):
        return dict(n=len(s),accuracy=float((np.sum(s>1e-9)+.5*np.sum(abs(s)<=1e-9))/len(s)),
                    ties=int(np.sum(abs(s)<=1e-9)))
    return dict(feature_names=FEATURES,weights=w.tolist(),scale=scale.tolist(),
                train_songs=len({v['song'] for v in tr}),heldout_songs=len({v['song'] for v in te}),
                train_pairs=len(X),heldout=metrics(score),by_probe={s:metrics(score[T==s]) for s in sorted(set(T))},
                chord_membership_baseline=metrics(Y[:,0]),limitation='Real-vs-nearby substituted notes, not ground truth aesthetic quality; alternate notes may be good.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--rwc',type=Path,required=True);p.add_argument('--chorus',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--minimum',type=int,default=60)
    a=p.parse_args();data,s=extract(a.rwc,a.chorus)
    if s['usable_songs']<a.minimum:raise ValueError('insufficient songs')
    r={'source':'RWC 2.0 and AIST annotations (noncommercial research only)','model':fit(data)}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':main()
