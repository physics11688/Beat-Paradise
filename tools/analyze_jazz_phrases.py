#!/usr/bin/env python3
"""Compare annotated WJazzD phrases to Beat Paradise solo phrases.
Aggregate only; no original note sequences exported.
Corpus: https://jazzomat.hfm-weimar.de/dbformat/dbformat.html
"""
import bisect, collections, json, math, re, sqlite3, statistics, sys
from pathlib import Path
def metrics(notes, next_on=None):
    # notes: beat onset, pitch, duration in beats, chord label
    ts,p,ds,ch=zip(*notes)
    n=len(p); steps=[b-a for a,b in zip(p,p[1:])]
    jumps=[i for i,x in enumerate(steps) if abs(x)>=5]
    span=max(ts[-1]+ds[-1]-ts[0],.01)
    peak=p.index(max(p))/max(1,n-1)
    direction=[(x>0)-(x<0) for x in steps if x]
    # Fraction of pitch movement contained in a single sustained direction.
    runs=[len(list(g)) for _,g in __import__('itertools').groupby(direction)]
    grams=[tuple(steps[i:i+3]) for i in range(max(0,len(steps)-2))]
    counts=collections.Counter(grams)
    result={'notes':n,'span_beats':span,'range':max(p)-min(p),
      'net_motion':p[-1]-p[0], 'peak_position':peak,
      'notes_per_beat':n/span,'leap_fraction':len(jumps)/max(1,len(steps)),
      'direction_changes':sum(a!=b for a,b in zip(direction,direction[1:]))/max(1,len(direction)-1),
      'longest_direction_run':max(runs,default=0),
      'repeated_interval_trigrams':sum(v-1 for v in counts.values())/max(1,len(grams)),
      'internal_silence_fraction':sum(max(0,b-a-d) for a,b,d in zip(ts,ts[1:],ds))/span,
      'end_duration_beats':ds[-1],'chord_changes':sum(a!=b for a,b in zip(ch,ch[1:])),
      'start_beat_phase':ts[0]%1,'end_beat_phase':ts[-1]%1}
    if next_on is not None:result['following_gap_beats']=max(0,next_on-ts[-1]-ds[-1])
    recover=[i for i in jumps if i+1<len(steps)]
    if recover:result['leap_step_reverse']=sum(steps[i]*steps[i+1]<0 and abs(steps[i+1])<=2 for i in recover)/len(recover)
    return result
def aggregate(rows):
    out={}
    for k in sorted(set().union(*(r.keys() for r in rows))):
        a=sorted(r[k] for r in rows if k in r)
        if a:out[k]={'n':len(a),'p10':round(a[round((len(a)-1)*.1)],4),'median':round(statistics.median(a),4),'p90':round(a[round((len(a)-1)*.9)],4),'mean':round(statistics.mean(a),4)}
    return out
def split_gap(notes,threshold):
    groups=[]
    for note in notes:
        if not groups or note[0]-groups[-1][-1][0]-groups[-1][-1][2]>=threshold:groups.append([])
        groups[-1].append(note)
    return groups
def summarize(groups):
    return [metrics(g,groups[i+1][0][0] if i+1<len(groups) else None) for i,g in enumerate(groups) if len(g)>=3]
def main():
    db=sqlite3.connect(sys.argv[1])
    score=json.loads(Path('tools/audio-score.json').read_text())
    report={'source':'WJazzD, Jazzomat Research Project','method':'Annotated PHRASE sections; additionally identical silence-gap segmentation for corpus and generated tracks. Time converted by beat interpolation. Minimum three notes. No note sequences exported. Chord changes count labels at note onsets, not all intervening changes.','corpus':{},'generated':{}}
    for style in ('BEBOP','HARDBOP','COOL','POSTBOP'):
        rows=[]; gaprows={x:[] for x in (.5,1.0)}; used=0; bad=0
        ids=db.execute("SELECT melid FROM solo_info WHERE style=? AND rhythmfeel='SWING'",(style,)).fetchall()
        for (mid,) in ids:
            beats=db.execute('SELECT onset,chord FROM beats WHERE melid=? ORDER BY onset',(mid,)).fetchall()
            times=[x[0] for x in beats]
            if len(times)<2 or any(b<=a for a,b in zip(times,times[1:])):bad+=1;continue
            def beatpos(t):
                k=max(0,min(len(times)-2,bisect.bisect_right(times,t)-1))
                return k+(t-times[k])/(times[k+1]-times[k])
            notes=[(beatpos(t),round(p),max(.001,beatpos(t+d)-beatpos(t)),beats[max(0,min(len(beats)-1,bisect.bisect_right(times,t)-1))][1] or '') for t,p,d in db.execute('SELECT onset,pitch,duration FROM melody WHERE melid=? ORDER BY eventid',(mid,))]
            sections=db.execute("SELECT start,end FROM sections WHERE melid=? AND type='PHRASE' ORDER BY start",(mid,)).fetchall()
            if not sections:bad+=1;continue
            # WJazzD relative event offsets: determine zero/one base and validate full coverage.
            base=sections[0][0]
            if base not in (0,1) or sections[-1][1]-base!=len(notes)-1 or any(a>b for a,b in sections) or any(b+1!=c for (_,b),(c,_) in zip(sections,sections[1:])):
                bad+=1;continue
            groups=[notes[a-base:b-base+1] for a,b in sections]
            rows.extend(summarize(groups))
            for x in gaprows:gaprows[x].extend(summarize(split_gap(notes,x)))
            used+=1
        if not rows:raise RuntimeError('No validated annotated phrases '+style)
        report['corpus'][style]={'solos':used,'excluded':bad,'phrases':len(rows),'annotated':aggregate(rows),'gap_segmentation':{str(x):{'phrases':len(v),'metrics':aggregate(v)} for x,v in gaprows.items()}}
    for i in (34,37):
        r=score['tracks'][i]; sec=next(s for s in r['sections'] if s['name']=='Solo')
        notes=[(t-sec['start']*4,n,d,r['harmony'][int(t//4)][int(t%4>=2)]['chord']) for c,t,n,d,v in r['events'] if c==2 and sec['start']*4<=t<(sec['start']+sec['bars'])*4]
        # Match corpus's measured physical timing using the same swing mapping as renderer.
        def sw(t):
            k=math.floor(t);f=t-k;q=r['swing'];return k+(2*q*f if f<=.5 else q+2*(1-q)*(f-.5))
        notes=[(sw(t),n,sw(t+d)-sw(t),ch) for t,n,d,ch in notes]
        report['generated'][r['title']]={'gap_segmentation':{str(x):{'phrases':len(v),'metrics':aggregate(v)} for x in (.5,1.0) if (v:=summarize(split_gap(notes,x)))}}
    Path(sys.argv[2]).write_text(json.dumps(report,indent=2,ensure_ascii=False))
    for name,info in report['corpus'].items():
        print(name,'solos',info['solos'],'excluded',info['excluded'],'phrases',info['phrases'])
    for name,info in {**report['corpus'],**report['generated']}.items():
        for threshold,data in info['gap_segmentation'].items():
            print(name,threshold,'phrases',data['phrases'],json.dumps({k:v['median'] for k,v in data['metrics'].items()}))
if __name__=='__main__':main()
