"""Theme-first, constrained candidate selection. Original notes only.
Learned integrity and recurrence scores are weak preferences, never objectives
to maximize without musical constraints. Research only (NC models).
"""
import argparse, copy, json, random, math
from pathlib import Path
import numpy as np
import train
import motif_learning as motif
import jsmel_score
from pop_seed import CHORDS, MELODY

SCALE={7,9,11,0,2,4,6}     # G major
CADENCES={3,7,11,15,19,23,27,31}
# Recurring identity anchors, including chorus hook, and final resolution.
FIXED={0,2,4,16,18,20,24,28,31}
ROLES=['verse','verse','pre-chorus','pre-chorus','chorus','chorus','chorus','chorus']

def arrays(bars,start):
    entries=[(p,i*4+t,d,set(v%12 for v in CHORDS[start+i][2])|{CHORDS[start+i][1]%12})
             for i,bar in enumerate(bars) for p,t,d in bar]
    p,t,d,tones=zip(*entries)
    t=np.array(t)
    return dict(p=np.array(p),t=t,d=np.array(d),T=len(bars)*4,tones=tones,strong=abs(t%4)<.001)

def describe(bars,start):
    q=arrays(bars,start)
    return train.vector(q)

def validate(bars,start):
    for i,bar in enumerate(bars):
        j=start+i
        if not bar or min(p for p,t,d in bar)<65 or max(p for p,t,d in bar)>86:return False
        if any(t<0 or d<.22 or t+d>4.00001 for p,t,d in bar):return False
        if any(t+d>u+1e-6 for (p,t,d),(q,u,e) in zip(bar,bar[1:])):return False
        # Protect final note and cadence length of each planned phrase.
        if j in CADENCES and bar[-1]!=MELODY[j][-1]:return False
        if j in FIXED and bar!=MELODY[j]:return False
    p=arrays(bars,start)['p']
    return max(abs(np.diff(p)),default=0)<=9

def mutate(rng,start):
    bars=copy.deepcopy(MELODY[start:start+4])
    # Coherent transformations of a seed phrase: passing tone, neighbor tone,
    # repeated note subdivision, or rhythmic displacement. No random pitch stream.
    for _ in range(rng.randint(1,4)):
        i=rng.randrange(4); j=start+i
        if j in FIXED:continue
        bar=bars[i]; k=rng.randrange(len(bar));p,t,d=bar[k]
        if k==0 or (j in CADENCES and k==len(bar)-1):continue
        typ=rng.randrange(4)
        tones={v%12 for v in CHORDS[j][2]}|{CHORDS[j][1]%12}
        if typ==0:
            # Neighbors are constrained to diatonic or chord pitches, and the
            # changed notes on sustained/strong beats must resolve or be chordal.
            choices=[q for q in range(p-3,p+4) if q!=p and q%12 in SCALE|tones]
            if t%2==0 or d>=1:choices=[q for q in choices if q%12 in tones]
            if choices:bar[k]=(rng.choice(choices),t,d)
        elif typ==1 and d>=.75 and k+1<len(bar):
            # Insert actual passing note towards the following anchor.
            q=bar[k+1][0]
            between=[v for v in range(min(p,q)+1,max(p,q)) if v%12 in SCALE]
            if between:
                split=round(d*.6*4)/4
                if split>=.25 and d-split>=.25:bar[k:k+1]=[(p,t,split),(min(between,key=lambda v:abs(p-v)),t+split,d-split)]
        elif typ==2 and d>=.75:
            split=round(d*.6*4)/4
            if split>=.25 and d-split>=.25:bar[k:k+1]=[(p,t,split),(p,t+split,d-split)]
        elif typ==3 and k+1<len(bar):
            u=bar[k+1][1]; gap=u-t-d
            if gap>=.24 and d>=.5:bar[k]=(p,t+.25,d-.25)
    return bars

def load_model(path,field,expected):
    m=json.loads(path.read_text())[field]
    if tuple(m['feature_names'])!=tuple(expected):raise ValueError('incompatible model')
    w=np.array(m['weights']);s=np.array(m['scale'])
    if not np.all(np.isfinite(w)) or not np.all(s>0):raise ValueError('invalid model')
    return m,w/s

def load_preference(path,force=False):
    """Listener model from preference.py (trained on real A/B choices)."""
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('kind')!='listener-preference':raise ValueError('not a preference.py model')
    if not data.get('usable') and not force:
        raise ValueError('preference model is not usable: '+'; '.join(data.get('warnings',[]))+' (use --force-preference to override)')
    _,pw=load_model(Path(path),'model',train.FEATURES)
    return pw

def generate(model_dir,seed=245,population=256,preference=None,preference_weight=.5,jsmel=None,jsmel_weight=.5,jsmel_rhythm=False):
    model,w=load_model(model_dir/'rwc.json','ranker',train.FEATURES)
    mm,mw=load_model(model_dir/'motifs.json','model',motif.FEATURES)
    rng=random.Random(seed)
    choices=[];out=[];reports=[]
    for i,role in enumerate(ROLES):
        start=i*4; original=MELODY[start:start+4]; base=describe(original,start)
        original_arr=arrays(original,start)
        med=model['section_profiles'].get(role,{})
        # Prechorus stats have just three training windows: don't use them.
        if med.get('windows',0)<30:med={}
        template=med.get('feature_median',{})
        def profile(v):
            # Broad feature bands, not a mandate to imitate the median.
            return sum(max(0,abs(v[train.FEATURES.index(key)]-template[key])/tol-1)**2
                       for key,tol in [('pitch_span',5),('note_density',.6),('rest_fraction',.16),
                                       ('duration_median',.6),('chord_tone_rate',.30)] if key in template)
        if jsmel is not None:
            lead=[(lp,(start-1)*4+lt,ld) for lp,lt,ld in out[-1][-1:]] if out else []
            base_bits=jsmel.mean_bits(lead+jsmel_score.flatten(original,i*4),jsmel_rhythm)
        candidates={repr(original):copy.deepcopy(original)}
        for _ in range(population):
            c=mutate(rng,start)
            if validate(c,start):candidates.setdefault(repr(c),c)
        ranked=[]
        for c in candidates.values():
            q=arrays(c,start);v=describe(c,start)
            delta=float((v-base)@w)
            # Out-of-domain ranker favoring fewer leaps etc. may erase hooks.
            # Saturation and distance penalty preserve the seed's character.
            similarity=motif.features(original_arr,q)
            integrity=float(np.clip(delta,-1.25,1.25))
            preservation=.8*(similarity[0]+similarity[2]-2)
            profile_delta=profile(base)-profile(v)
            recur=0.
            if i>=6:
                ref=arrays(out[(i-2)*4:(i-1)*4],(i-2)*4)
                recur=float(np.clip((motif.features(ref,q)-motif.features(ref,original_arr))@mw,-1,1))
            boundary=abs(out[-1][-1][0]-c[0][0][0]) if out else 0
            if boundary>9:continue
            # Listener term: the only score component learned from real listening choices.
            listener=float(np.clip((v-base)@preference,-1,1)) if preference is not None else 0.
            # JSMel term: is the pitch contour (interval given the previous one), including
            # the step in from the previous phrase, typical of 544 songs familiar in Japan?
            # Rhythm is off by default: JSMel's older songs rarely use pop syncopation.
            familiar=0.;bits=None
            if jsmel is not None:
                lead=[(lp,(start-1)*4+lt,ld) for lp,lt,ld in out[-1][-1:]] if out else []
                bits=jsmel.mean_bits(lead+jsmel_score.flatten(c,i*4),jsmel_rhythm)
                familiar=float(np.clip(base_bits-bits,-1,1))
            score=.70*integrity+.15*profile_delta+preservation+.40*recur+preference_weight*listener+jsmel_weight*familiar
            ranked.append((score,repr(c),c,delta,recur,float(similarity[0]),float(similarity[2]),listener,familiar,bits))
        if not ranked:raise ValueError(f'no valid phrase {i}')
        ranked.sort(key=lambda x:(-x[0],x[1]))
        sel=ranked[0];out.extend(sel[2])
        reports.append(dict(bars=[start+1,start+4],unique_candidates=len(candidates),selected_score=sel[0],integrity_delta=sel[3],recurrence_delta_clipped=sel[4],interval_similarity=sel[5],rhythm_similarity=sel[6],changed=sel[2]!=original,listener_delta_clipped=sel[7],jsmel_delta_clipped=sel[8],jsmel_bits_per_event=sel[9],jsmel_seed_bits_per_event=base_bits if jsmel is not None else None))
    if not validate(out,0):raise ValueError('invalid full result')
    return out,dict(seed=seed,population_per_phrase=population,training_songs=model['train_songs'],
                    heldout_songs=model['heldout_songs'],motif_training_songs=mm['train_songs'],
                    changed_bars=sum(a!=b for a,b in zip(out,MELODY)),phrases=reports,
                    listener_preference_weight=preference_weight if preference is not None else 0,
                    jsmel_weight=jsmel_weight if jsmel is not None else 0,
                    jsmel_melodies=jsmel.melodies if jsmel is not None else 0,
                    jsmel_mode=('interval+length+rest' if jsmel_rhythm else 'pitch contour') if jsmel is not None else None,
                    status='Original manually designed theme & harmony; mutations automatically ranked; no listening-quality claim.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=245)
    p.add_argument('--soundfont',type=Path)
    p.add_argument('--preference',type=Path,help='listener model from preference.py')
    p.add_argument('--preference-weight',type=float,default=.5)
    p.add_argument('--force-preference',action='store_true')
    p.add_argument('--jsmel',type=Path,help='jsmel.json from jsmel.py: prefer note motion typical of JSMel songs')
    p.add_argument('--jsmel-weight',type=float,default=.5)
    p.add_argument('--jsmel-rhythm',action='store_true',help='also score note length/rest (favors older, plainer rhythms)')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    pref=load_preference(a.preference,a.force_preference) if a.preference else None
    js=jsmel_score.Scorer.load(a.jsmel) if a.jsmel else None
    melody,report=generate(a.models,a.seed,preference=pref,preference_weight=a.preference_weight,jsmel=js,jsmel_weight=a.jsmel_weight,jsmel_rhythm=a.jsmel_rhythm)
    if report['changed_bars']==0:raise ValueError('no selected variations')
    (a.out/'report.json').write_text(json.dumps(report,indent=2))
    (a.out/'melody.json').write_text(json.dumps(melody,indent=2))
    print(json.dumps(report,indent=2))
    if a.soundfont:
        from pop_render import render_song
        for label,notes in [('baseline',MELODY),('learned',melody)]:
            render_song(notes,a.out/label,a.soundfont)
if __name__=='__main__':main()
