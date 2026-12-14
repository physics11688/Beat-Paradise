#!/usr/bin/env python3
"""Aggregate WJazzD style statistics; never export source melodies.
Source: Jazzomat Research Project, WJazzD v2.1, ODbL 1.0.
https://jazzomat.hfm-weimar.de/download/download.html
"""
import argparse, bisect, collections, json, math, random, sqlite3, statistics
from pathlib import Path

def analyze(path):
    db=sqlite3.connect(path)
    out={}
    for style in ('BEBOP','HARDBOP','POSTBOP','COOL'):
        ids=[x[0] for x in db.execute("SELECT melid FROM solo_info WHERE style=? AND rhythmfeel='SWING'",(style,))]
        intervals=collections.Counter(); gaps=collections.Counter(); transitions=collections.defaultdict(collections.Counter)
        swing=[]; delays=[]; gates=[]; count=0
        for mid in ids:
            beats=[x[0] for x in db.execute('SELECT onset FROM beats WHERE melid=? ORDER BY onset',(mid,))]
            notes=list(db.execute('SELECT onset,pitch,duration,division,tatum FROM melody WHERE melid=? ORDER BY onset',(mid,)))
            if len(beats)<3: continue
            seq=[]
            for onset,pitch,duration,division,tatum in notes:
                k=bisect.bisect_right(beats,onset)-1
                if not 0<=k<len(beats)-1: continue
                length=beats[k+1]-beats[k]
                if not .15<length<1.5: continue
                frac=(onset-beats[k])/length
                if division==2 and tatum==2 and .45<frac<.85: swing.append(frac)
                if division==2 and tatum==1 and 0<=frac<.2: delays.append(frac*length)
                seq.append((onset,round(pitch),duration,length))
            prev=None
            for a,b in zip(seq,seq[1:]):
                gap=(b[0]-a[0])/a[3]
                if not .12<gap<3: prev=None; continue
                step=b[1]-a[1]; units=min(8,max(1,round(gap*2)))
                if abs(step)<=12:
                    intervals[step]+=1
                    if prev is not None: transitions[str(prev)][step]+=1
                    prev=step
                else: prev=None
                gaps[units]+=1
                gates.append(min(1.2,max(.1,a[2]/(b[0]-a[0]))));count+=1
        if count<100: raise ValueError('Insufficient sample: '+style)
        med=lambda a: round(statistics.median(a),4) if a else None
        out[style]={'solos':len(ids),'pairs':count,'intervals':dict(intervals),'gap_units':dict(gaps),'transitions':{k:dict(v) for k,v in transitions.items()},'swing_fraction':med(swing),'downbeat_delay_seconds':med(delays),'gate':med(gates)}
    return {'source':'Weimar Jazz Database v2.1 (Jazzomat Research Project), ODbL 1.0','url':'https://jazzomat.hfm-weimar.de/download/download.html','method':'Aggregated adjacent intervals and IOI bins; no source note sequences exported. Timing estimates use annotated beats, positive downbeat offsets only, not an unbiased replication of Nelias et al.','styles':out}

def main():
    p=argparse.ArgumentParser();p.add_argument('database');p.add_argument('output');a=p.parse_args()
    Path(a.output).write_text(json.dumps(analyze(a.database),indent=2,sort_keys=True)+'\n')
if __name__=='__main__': main()
