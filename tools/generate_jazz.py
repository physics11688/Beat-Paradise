#!/usr/bin/env python3
"""Create original solos using aggregate WJazzD interval/IOI distributions.
No source melodies are loaded or copied. The harmonic and phrase constraints
are original design choices, not learned from WJazzD.
"""
import json, math, random, re, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def weighted(rng, items):
    return rng.choices([x for x,w in items],weights=[w for x,w in items],k=1)[0]
def chart(notes):
    out=[]; t=0
    def span(end,hit):
        nonlocal t
        first=True
        while t<end:
            d=next(d for d in (16,8,4,3,2,1) if t+d<=end and (t//4==(t+d-1)//4 if d==3 else t%d==0))
            out.append([d/4,hit,0,int(hit and not first)])
            t+=d; first=False
    for start,pitch,dur in notes:
        span(start,0);span(start+dur,1)
    span(16,0)
    assert t==16
    return out
def generate(row, stats, seed):
    rng=random.Random(seed)
    old=row['events']; accompaniment=[e for e in old if e[0]!=2]
    intervals={int(k):v for k,v in stats['intervals'].items()}
    transitions={int(k):{int(d):n for d,n in v.items()} for k,v in stats['transitions'].items()}
    gaps={int(k):v for k,v in stats['gap_units'].items()}
    ratio=stats['swing_fraction']; gate=stats['gate']
    assert .5<ratio<.75 and .4<gate<=1.2
    row['swing']=ratio
    bars=[]; melody=[]; pitch=70; prev=0
    def harmony(b,beat):
        t=b*4+beat
        keys=[e for e in accompaniment if e[0]==1 and b*4<=e[1]<(b+1)*4]
        if not keys: return {0,3,7,10}
        times=sorted(set(e[1] for e in keys))
        at=min(times,key=lambda x:abs(x-t))
        return {e[2]%12 for e in keys if e[1]==at}
    for b in range(row['bars']):
        notes=[]; last=b==row['bars']-1
        # Breath and density vary by phrase; do not fill every subdivision.
        t=2 if b%4==0 else (0 if b%4==1 else rng.choice([0,0,2]))
        end=12 if b%4==3 and not last else 16
        while t<end:
            beat=t/4; pcs=harmony(b,beat)
            if last and t>=8:
                final=min((n for n in range(60,77) if n%12==(10 if seed==35 else 8)),key=lambda n:abs(n-pitch))
                notes.append((t,final,16-t));pitch=final;break
            # Mix first-order and conditional interval counts, regularized to prevent dead ends.
            pool=[]
            for step,count in intervals.items():
                n=pitch+step
                if not 58<=n<=84:continue
                weight=(count/max(1,sum(intervals.values()))+.85*transitions.get(prev,{}).get(step,0)/max(1,sum(transitions.get(prev,{}).values())))
                if t%4==0:weight*=3.2 if n%12 in pcs else .35
                else:weight*=1.4 if n%12 in pcs else 1
                if abs(step)>7:weight*=.45
                if n==pitch:weight*=.65
                if (pitch>79 and step>0) or (pitch<63 and step<0):weight*=.15
                if weight>0:pool.append((n,weight))
            n=weighted(rng,pool);prev=n-pitch;pitch=n
            gap=2*weighted(rng,[(k,v*(1.25 if k==1 and seed==35 else 1)) for k,v in gaps.items() if 1<=k<=4])
            gap=min(gap,end-t)
            # Reserve room for a resolved ending and allow genuine rests.
            if last and t<8:gap=min(gap,8-t)
            dur=gap if gap<=2 or rng.random()<.62 else max(2,gap-2)
            notes.append((t,n,dur));t+=gap
        bars.append(chart(notes))
        for k,(t,n,dur) in enumerate(notes):
            # Articulation from median note/IOI ratio, with longer phrase endings.
            g=min(.98,gate+(.08 if k==len(notes)-1 else 0))
            v=83+(7 if t%4==2 else 0)+(4 if k==0 else 0)+rng.randint(-5,5)
            melody.append([2,b*4+t/4,n,round(dur/4*g,5),v])
    row['events']=sorted(accompaniment+melody,key=lambda e:(e[1],e[0],e[2]))
    row['file']=f'v10-corpus-track-{seed:03}.mp3'
    targets=[]
    for b,bar in enumerate(bars):
        t=b*4
        for d,hit,a,tie in bar:
            if hit and not tie:targets.append(t)
            t+=d
        assert t==(b+1)*4
    assert targets==[e[1] for e in row['events'] if e[0]==2]
    return bars
def main():
    stats=json.loads(Path(sys.argv[1]).read_text())['styles']
    scorepath=ROOT/'tools/audio-score.json'; htmlpath=ROOT/'docs/index.html'
    score=json.loads(scorepath.read_text()); h=htmlpath.read_text()
    match=re.search(r'^const stages=(.*);$',h,re.M)
    stages=json.loads(match[1])
    for i,style in ((34,'BEBOP'),(37,'HARDBOP')):
        row=score['tracks'][i]; s=stages[i]
        assert row['title']==s['title']
        s['bars']=generate(row,stats[style],i+1); s['swing']=row['swing']
        s['desc']='実演統計モデル · '+('ビバップ' if i==34 else 'ハードバップ')
        print(row['title'], 'solos',stats[style]['solos'],'swing',row['swing'],'hits',sum(e[0]==2 for e in row['events']))
    for s,row in zip(stages,score['tracks']):
        assert (s['title'],s['bpm'],len(s['bars']))==(row['title'],row['bpm'],row['bars'])
        assert all(0<=t<t+d<=row['bars']*4+1e-8 and 0<=n<=127 and 1<=v<=127 for c,t,n,d,v in row['events'])
    h=h[:match.start(1)]+json.dumps(stages,ensure_ascii=False,separators=(',',':'))+h[match.end(1):]
    h=h.replace('0.55-dev.4','0.55-dev.5')
    h=h.replace('function swingRatio(st){return !st.buffer', 'function swingRatio(st){if(!st.buffer&&Number.isFinite(st.swing))return st.swing;return !st.buffer')
    h=h.replace('Swing：8分音符2つを3連符の4分音符と8分音符として演奏','Swing：実演統計または標準スウィング')
    h=h.replace("SWING 2:1 · ","SWING · ")
    # Don't show an exact triplet equation for empirical ratios.
    h=h.replace('if(swingRatio(st)>.5)s+=','if(st.swing)s+=\'<text x="\'+FIRST_X+\'" y="15" font-size="12" font-style="italic">Swing \' + Math.round(st.swing*100) + \'%</text>\';else if(swingRatio(st)>.5)s+=')
    scorepath.write_text(json.dumps(score,ensure_ascii=False,separators=(',',':')))
    htmlpath.write_text(h)
if __name__=='__main__':main()
