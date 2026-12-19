"""Joint symbolic rhythmic and melodic context ranker, research only.
Learns discrimination of *nearby* edits to central notes, not musical taste.
MIDI-beat alignment is used as symbolic timing, not performance microtiming.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from train import extract,signature
from detail_learning import features as pitch_features,FEATURES as PITCH_FEATURES

RHYTHM_FEATURES=('ioi_in','ioi_out','duration','prev_gap','next_gap','on_quarter','on_eighth',
    'on_quarter_grid_distance','on_eighth_grid_distance','long_short_ratio','duration_fraction',
    'anticipation','cross_beat','duration_vs_previous','short_after_leap','long_after_leap',
    'step_short','step_long','repeat_short','repeat_long','passing_short','tension_long',
    'resolution_delayed','landing_on_beat','gap_after_turn','interval_duration')
FEATURES=PITCH_FEATURES+RHYTHM_FEATURES
def feat(a,b,c):
    # tuple pitch, absolute beat, duration, chord pcs, downbeat
    p,t,d,tones,accent=b; pp,pt,pd,prevtones,_=a; np_,nt,nd,nexttones,_=c
    base=pitch_features(pp,p,np_,d,accent,tones,prevtones,nexttones)
    ein=max(.03,t-pt);eout=max(.03,nt-t);g1=max(0,t-pt-pd);g2=max(0,nt-t-d)
    q=abs(t-round(t));e=abs(t*2-round(t*2))/2
    i=p-pp;j=np_-p;step=0<abs(i)<=2;leap=abs(i)>=5;repeat=i==0;ct=p%12 in tones
    passing=(not ct and pp%12 in prevtones and np_%12 in nexttones and 0<abs(i)<=2 and 0<abs(j)<=2 and i*j>0)
    vals=[min(ein,4),min(eout,4),min(d,4),min(g1,4),min(g2,4),q<=.125,e<=.09,q,e,
          min(3,abs(math.log(ein/eout))),min(1.5,d/eout),q>.125 and t<math.ceil(t)<t+d,
          math.floor(t+.05)<math.floor(t+d-.05),min(3,abs(math.log(max(.03,d)/max(.03,pd)))),
          leap and d<=.5,leap and d>=.9,step and d<=.5,step and d>=.9,
          repeat and d<=.5,repeat and d>=.9,passing and d<=.75,not ct and d>=1,
          not ct and np_%12 in nexttones and 0<abs(j)<=2 and eout>=1.25,
          leap and q<=.125,i*j<0 and g2>=.25,min(12,abs(i))*min(d,2)]
    return np.r_[base,vals]

def triples(w):
    # Quantize *both* positive and alternate events to the same sixteenth-note
    # grid, avoiding a classifier that merely detects fake fractional durations.
    out=[]
    for p,t,d,tones,strong in zip(w['p'],w['t'],w['d'],w['tones'],w['strong']):
        tt=round(float(t)*4)/4
        end=round(float(t+d)*4)/4
        if end<=tt:end=tt+.25
        out.append((int(p),tt,end-tt,tones,bool(strong)))
    for a,b in zip(out,out[1:]):
        if a[1]+a[2]>b[1]+.001:return []
    return out

def samples(ws,seed):
    rng=np.random.default_rng(seed);out=[];groups=[]
    for w in ws:
        ns=triples(w)
        for a,b,c in zip(ns,ns[1:],ns[2:]):
            if not a[3] or not b[3] or not c[3]:continue
            p,t,d,tones,accent=b;f=feat(a,b,c)
            # Ensure original onset/duration are represented without overlap;
            # permit same harmonic context only for within-beat displacements.
            opts=[]
            for dt in (-.5,-.25,.25,.5):
                tt=t+dt
                if tt<a[1]+a[2]-.025 or tt>=c[1]-.2:continue
                if math.floor(t+.05)!=math.floor(tt+.05):continue
                dd=min(d,c[1]-tt)
                if dd<.2:continue
                opts.append((p,tt,dd,tones,False))
            for dd in (d-.5,d-.25,d+.25,d+.5):
                if .15<=dd<=c[1]-t+.025 and abs(dd-d)>.08:opts.append((p,t,dd,tones,accent))
            if opts:
                q=opts[int(rng.integers(len(opts)))];g=feat(a,q,c)
                if not np.allclose(f,g):out.append(f-g);groups.append('rhythm_edit')
                alt=[p+i for i in (-3,-2,-1,1,2,3)]
                if alt:
                    jp=int(rng.choice(alt));g=feat(a,(jp,*q[1:]),c)
                    if not np.allclose(f,g):out.append(f-g);groups.append('joint_edit')
            same=[p+i for i in (-4,-3,-2,-1,1,2,3,4) if ((p+i)%12 in tones)==(p%12 in tones)]
            if same:
                jp=int(rng.choice(same));g=feat(a,(jp,*b[1:]),c)
                if not np.allclose(f,g):out.append(f-g);groups.append('pitch_same_harmony')
    return np.asarray(out),np.asarray(groups)

def train(X):
    scale=np.maximum(np.std(X,axis=0),.05);Z=X/scale;w=np.zeros(Z.shape[1])
    for _ in range(330):
        w-=.15*(-(Z.T@(1/(1+np.exp(np.clip(Z@w,-40,40)))))/len(Z)+.035*w)
    return w,scale

def fit(data):
    artists=sorted({w['artist'] for w in data},key=lambda x:hashlib.sha256(x.encode()).hexdigest())
    held=set(artists[:max(1,len(artists)//5)]);tr=[w for w in data if w['artist'] not in held];sig={signature(w) for w in tr}
    te=[w for w in data if w['artist'] in held and signature(w) not in sig]
    X,_=samples(tr,31);Y,G=samples(te,32)
    if not len(X) or not len(Y):raise ValueError('not enough comparisons')
    w,s=train(X);pw,ps=train(X[:,:len(PITCH_FEATURES)])
    pred=Y/s@w;base=Y[:,:len(PITCH_FEATURES)]/ps@pw
    def acc(v):return {'n':len(v),'accuracy':float((sum(v>1e-9)+.5*sum(abs(v)<=1e-9))/len(v))}
    return dict(feature_names=FEATURES,weights=w.tolist(),scale=s.tolist(),train_songs=len({x['song'] for x in tr}),heldout_songs=len({x['song'] for x in te}),train_pairs=len(X),
                heldout=acc(pred),pitch_only=acc(base),by_probe={g:{'joint':acc(pred[G==g]),'pitch_only':acc(base[G==g])} for g in sorted(set(G))},
                limitation='Synthetic local edit discrimination, NOT human aesthetic rating. Alignment annotations may include imperfections; no recording expressive timing targets.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--rwc',type=Path,required=True);p.add_argument('--chorus',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--minimum',type=int,default=60);a=p.parse_args()
    d,s=extract(a.rwc,a.chorus)
    if s['usable_songs']<a.minimum:raise ValueError('not enough songs')
    r={'source':'RWC 2.0 and AIST annotations, NC research only','model':fit(d)}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r['model'].items() if k not in ('weights','scale','feature_names')},indent=2))
if __name__=='__main__':main()
