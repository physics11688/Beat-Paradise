#!/usr/bin/env python3
"""RWC J-pop research: supervised phrase-ranking probes, section profiles, and
a separate historical Japanese melody model. Never copy source phrases to
generated output. No raw corpus, weights, or NC data are committed."""
import argparse, bisect, collections as C, csv, hashlib, io, json, math, re, sys, zipfile
from pathlib import Path
import numpy as np

RWC_COMMIT = "0a1a6c31dbe73a7f5d44f7caef8cd0999402a4c2"
ARCHIVE_COMMIT = "994499597853664890b517711f97df9f47c0358a"
FEATURES = ("mean_interval","large_leap_rate","octave_reversal_rate","direction_change",
            "pitch_span","repeat_rate","note_density","duration_median","duration_var",
            "rest_fraction","offbeat_rate","chord_tone_rate","accent_chord_tone_rate",
            "leap_recovery","end_chord_tone","pitch_class_entropy","rhythm_recurrence")
SECTIONS=("verse","pre-chorus","chorus","bridge","other")
def rows(path): return list(csv.DictReader(path.open(encoding="utf-8-sig"),delimiter=";"))
def vlq(d,i):
    z=0
    for _ in range(4):
        b=d[i];i+=1;z=(z<<7)|(b&127)
        if b<128:return z,i
    raise ValueError("invalid vlq")
def parse_midi(path):
    raw=path.read_bytes()
    if raw[:4]!=b"MThd":raise ValueError("not a MIDI")
    division=int.from_bytes(raw[12:14],"big")
    if division==0 or division&0x8000:raise ValueError("unsupported MIDI division")
    offset=8+int.from_bytes(raw[4:8],"big"); tracks=[];tempos=[(0,500000)]
    while offset+8<=len(raw):
        if raw[offset:offset+4]!=b"MTrk":raise ValueError("invalid track")
        size=int.from_bytes(raw[offset+4:offset+8],"big");d=raw[offset+8:offset+8+size]
        offset+=8+size; i=tick=0;status=None;name="";active={};out=[]
        while i<len(d):
            dt,i=vlq(d,i);tick+=dt
            if d[i]>=128:
                status=d[i];i+=1
            if status==0xff:
                typ=d[i];i+=1;length,i=vlq(d,i);payload=d[i:i+length];i+=length
                if typ==3:name=payload.decode("latin1").strip()
                elif typ==0x51 and length==3:tempos.append((tick,int.from_bytes(payload,"big")))
                elif typ==0x2f:break
                status=None;continue
            if status in (0xf0,0xf7):
                length,i=vlq(d,i);i+=length;status=None;continue
            if status is None or status>=0xf0:raise ValueError("unsupported MIDI event")
            kind=status&0xf0;ch=status&15
            p=d[i];i+=1
            if kind in (0xc0,0xd0):continue
            v=d[i];i+=1
            if kind==0x90 and v:
                if (ch,p) in active:
                    a=active.pop((ch,p));out.append((a,tick,p,ch))
                active[(ch,p)]=tick
            elif kind==0x80 or (kind==0x90 and not v):
                a=active.pop((ch,p),None)
                if a is not None and tick>a:out.append((a,tick,p,ch))
        tracks.append((name,out))
    tm=dict(tempos);ticks=sorted(tm);times=[0.]
    for a,b in zip(ticks,ticks[1:]):times.append(times[-1]+(b-a)*tm[a]/division/1e6)
    def sec(t):
        i=bisect.bisect_right(ticks,t)-1
        return times[i]+(t-ticks[i])*tm[ticks[i]]/division/1e6
    return [(name,sorted((sec(a),sec(b),p) for a,b,p,ch in notes if ch!=9)) for name,notes in tracks]
PCS={"C":0,"D":2,"E":4,"F":5,"G":7,"A":9,"B":11}
def tone_set(label):
    m=re.fullmatch(r"([A-G])([#b]*):([^/]+)(?:/.*)?",label)
    if not m:return None
    root=(PCS[m[1]]+m[2].count("#")-m[2].count("b"))%12
    q=m[3].lower()
    sets={"maj":(0,4,7),"min":(0,3,7),"dim":(0,3,6),"aug":(0,4,8),"sus2":(0,2,7),"sus4":(0,5,7),
          "maj6":(0,4,7,9),"min6":(0,3,7,9),"7":(0,4,7,10),"maj7":(0,4,7,11),"min7":(0,3,7,10),
          "hdim7":(0,3,6,10),"dim7":(0,3,6,9),"maj9":(0,4,7,11,2),"min9":(0,3,7,10,2),
          "9":(0,4,7,10,2),"sus4(b7)":(0,5,7,10)}
    if q in sets:return {(root+x)%12 for x in sets[q]}
    # Unknown extensions omitted rather than made-up chord tones.
    return None
def sections(path):
    out=[]
    for l in path.read_text(encoding="utf-8-sig").splitlines():
        m=re.match(r'\s*(\d+)\s+(\d+)\s+"([^"]+)"',l)
        if m:
            a,b,name=int(m[1])/100,int(m[2])/100,m[3].lower()
            s=next((x for x in SECTIONS[:-1] if name.startswith(x)),"other")
            out.append((a,b,s))
    return out
def extract(rwc,chorus):
    mapping=C.defaultdict(list)
    for r in rows(rwc/"metadata_mapping_vocals.csv"):mapping[r["RWCID"]].append(r)
    data=[]; rejected=[]; chord_events=0; categories=C.Counter(); qualities=C.Counter(); artists=set(); valid_songs=set(); song_stats=[]
    for m in rows(rwc/"metadata.csv"):
        k=m["RWCID"]
        if m["CollID"]!="P" or m["GenreSub"]!="J-pop":continue
        midi=rwc/"MIDI_aligned"/(k+".mid")
        if not midi.exists():continue
        try:
            tracks=parse_midi(midi)
            # Match verified track name and reported index; never max pitch.
            candidates=mapping[k]
            if not candidates:raise ValueError("no vocal mapping")
            if any("instead of the  main vocal" in x["comment"] for x in candidates):
                raise ValueError("known backing-vocal contamination")
            main=candidates[0]
            if "not the main" in main["comment"].lower():raise ValueError("not main-vocal mapping")
            target=main["MIDITrackName"].strip().lower()
            idx=int(main["MIDITrackNo"])
            indices=[i for i in (idx,idx-1) if 0<=i<len(tracks) and tracks[i][0].strip().lower()==target]
            if not indices:
                indices=[i for i,(name,_) in enumerate(tracks) if name.strip().lower()==target]
            if len(indices)!=1:raise ValueError(f"ambiguous vocal track {target}: {indices}")
            notes=tracks[indices[0]][1]
            if len(notes)<10:raise ValueError("too few mapped vocal notes")
            # Absolute register is as notated; cross-song comparisons use song-relative register.
            starts=np.array([a for a,_,_ in notes]); all_p=np.array([p for _,_,p in notes])
            mid=float(np.median(all_p))
            beat=rows(rwc/"beats"/(k+".csv"))
            bt=np.array([float(a["t"]) for a in beat]);down=[i for i,a in enumerate(beat) if a["beat"]=="1"]
            ch=rows(rwc/"chords"/(k+".csv"));ct=np.array([float(a["t_start"]) for a in ch]);tone=[tone_set(a["chord"]) for a in ch]
            cs=sections(chorus/("RM-P"+k[-3:]+".CHORUS.TXT"))
            if not cs:raise ValueError("missing section labels")
            def beat_pos(t):return float(np.interp(t,bt,np.arange(len(bt))))
            for a in ch:
                if tone_set(a["chord"]) is not None:qualities[a["chord"].split(":")[1].split("/")[0]]+=1
            accepted=0
            # Four-bar grids within annotated sections; shorter sections use two bars. Not true phrase boundaries.
            for b0,b1,section in cs:
                if section=="other":continue
                bars=4
                ds=[i for i in range(len(down)-bars) if bt[down[i]]>=b0-.10 and bt[down[i+bars]]<=b1+.10]
                if not ds:
                    bars=2
                    ds=[i for i in range(len(down)-bars) if bt[down[i]]>=b0-.10 and bt[down[i+bars]]<=b1+.10]
                for di in ds[::bars]:
                    ia,ib=down[di],down[di+bars]
                    ta,tb=bt[ia],bt[ib]
                    # Meter is measured from annotations rather than forced to 4/4.
                    if (ib-ia) not in tuple(bars*m for m in (3,4,5,6)):continue
                    lo,hi=np.searchsorted(starts,[ta-.04,tb-.04])
                    ns=notes[lo:hi]
                    if len(ns)<5:continue
                    if any(x[1]>y[0]+.08 for x,y in zip(ns,ns[1:])):continue
                    pp=np.array([p for a,b,p in ns],dtype=int)
                    t=np.array([max(0,beat_pos(a)-ia) for a,b,p in ns])
                    d=np.array([max(.03,min(ib-ia,beat_pos(b)-ia)-aa) for aa,(a,b,p) in zip(t,ns)])
                    if max(t)>=ib-ia:continue
                    chord_idx=np.maximum(0,np.searchsorted(ct,[a for a,b,p in ns],side="right")-1)
                    tones=[tone[i] for i in chord_idx]
                    if sum(x is not None for x in tones)<len(tones)*.75:continue
                    strong=np.array([min(abs(beat_pos(a)-j) for j in down[di:di+bars])<=.15 for a,b,p in ns])
                    data.append(dict(song=k,artist=m["Artist"],section=section,p=pp,t=t,d=d,T=ib-ia,tones=tones,strong=strong,register=float(np.median(pp)-mid)))
                    accepted+=1; categories[section]+=1
            if accepted:
                valid_songs.add(k); artists.add(m["Artist"]);chord_events+=len(ch);song_stats.append(dict(song=k,tempo=float(m["Tempo"]),windows=accepted))
            else:rejected.append((k,"no valid windows"))
        except Exception as e:rejected.append((k,str(e)))
    return data,dict(usable_songs=len(valid_songs),artists=len(artists),chord_events=chord_events,section_windows=dict(categories),chord_qualities=dict(qualities),song_stats=song_stats,rejected=rejected)

def features(p,t,d,T,tones,strong):
    dif=np.diff(p);absd=np.abs(dif);n=max(len(p),1);dur=d
    mask=np.array([x is not None for x in tones])
    valid=np.array([x is not None and int(v)%12 in x for v,x in zip(p,tones)])
    accent=mask&strong
    c=np.bincount(p%12,minlength=12)/n
    r=np.round(np.diff(t)*4)/4
    # rhythm recurrence at two-note granularity
    rec=1-len(set(zip(r[:-1],r[1:])))/max(1,len(r)-1)
    gaps=np.minimum(d,np.r_[np.diff(t),max(0,T-t[-1])])
    leaps=absd[:-1]>=5
    return np.array([np.mean(absd),np.mean(absd>=7),np.mean((absd[:-1]>=10)&(dif[:-1]*dif[1:]<0)) if len(dif)>1 else 0,
        np.mean(dif[:-1]*dif[1:]<0) if len(dif)>1 else 0,np.ptp(p),np.mean(dif==0),len(p)/T,np.median(dur),np.std(dur),
        max(0,1-np.sum(gaps)/T),np.mean(abs(t-np.round(t))>.12),
        np.sum(valid)/max(1,mask.sum()),np.sum(valid&accent)/max(1,accent.sum()),
        np.mean(dif[:-1][leaps]*dif[1:][leaps]<0) if leaps.any() else .5,
        float(valid[-1]) if mask[-1] else .5,-sum(float(x)*math.log(float(x)) for x in c if x>0),rec])
def vector(w,p=None,t=None,d=None):
    return features(w["p"] if p is None else p,w["t"] if t is None else t,w["d"] if d is None else d,w["T"],w["tones"],w["strong"])
def signature(w):
    return (tuple(np.diff(w["p"])),tuple(np.rint(np.diff(w["t"])*4).astype(int)))
def pair_examples(ws,seed):
    rng=np.random.default_rng(seed); out=[]; labels=[]
    for w in ws:
        p,t,d=w["p"],w["t"],w["d"]; v=vector(w); n=len(p)
        octaves=p.copy(); octaves[np.arange(1,n,2)]+=rng.choice([-12,12])
        shifted=p+rng.choice([1,2,5,6,10,11])
        rhythm=d[rng.permutation(n)] # timing profile misplaced, not a true negative from humans
        for label,q,dd in (("pitch_shuffle",rng.permutation(p),d),("octave_displacement",octaves,d),("harmonic_shift",shifted,d),("duration_shuffle",p,rhythm)):
            bad=vector(w,p=q,d=dd)
            if not np.allclose(v,bad):out.append(v-bad);labels.append(label)
    return np.array(out),labels
def fit_ranker(data):
    # deterministic blocked split by artist, plus remove exact relative melody/rhythm overlap.
    artists=sorted({x["artist"] for x in data},key=lambda x:hashlib.sha256(x.encode()).hexdigest())
    if len(artists)<3:raise ValueError("need >=3 distinct artists")
    held=set(artists[:max(1,len(artists)//5)])
    train=[w for w in data if w["artist"] not in held];test=[w for w in data if w["artist"] in held]
    sig={signature(w) for w in train}; before=len(test);test=[w for w in test if signature(w) not in sig]
    X,_=pair_examples(train,7);Y,L=pair_examples(test,8)
    if not len(X) or not len(Y):raise ValueError("empty train/test")
    scale=np.maximum(np.std(X,axis=0),.01)
    Z=X/scale; weights=np.zeros(Z.shape[1])
    for _ in range(450):
        margins=np.clip(Z@weights,-40,40);grad=-(Z.T@(1/(1+np.exp(margins))))/len(Z)+.025*weights
        weights-=.15*grad
    score=Y/scale@weights
    accuracy={l:float(np.mean(score[np.array(L)==l]>0)) for l in sorted(set(L))}
    profiles={}
    for s in SECTIONS:
        ws=[w for w in train if w["section"]==s]
        if ws:
            f=np.array([vector(w) for w in ws])
            profiles[s]={"windows":len(ws),"median_register_relative_to_song":float(np.median([w["register"] for w in ws])),"feature_median":dict(zip(FEATURES,np.median(f,axis=0)))}
    return dict(train_songs=len({w["song"] for w in train}),heldout_songs=len({w["song"] for w in test}),
                train_windows=len(train),heldout_windows=len(test),heldout_artists=sorted(held),
                exact_overlap_removed=before-len(test),training_pairs=len(X),heldout_pairs=len(Y),
                heldout_pair_accuracy=float(np.mean(score>0)),by_corruption=accuracy,
                feature_names=FEATURES,weights=weights.tolist(),scale=scale.tolist(),section_profiles=profiles,
                limitation="Synthetic integrity probes, not real-song quality or listening scores; duration shuffle may be difficult. No melody generation performed.")

def main():
    p=argparse.ArgumentParser();p.add_argument("--rwc",type=Path,required=True);p.add_argument("--chorus",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--minimum-songs",type=int,default=10);a=p.parse_args()
    data,stats=extract(a.rwc,a.chorus)
    print(json.dumps(stats,ensure_ascii=False,indent=2))
    if stats["usable_songs"]<a.minimum_songs:raise SystemExit("insufficient usable RWC songs")
    result=dict(source="RWC 2.0 and AIST annotation, non-commercial research only",rwc_commit=RWC_COMMIT,archive_commit=ARCHIVE_COMMIT,stats=stats,ranker=fit_ranker(data))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result["ranker"].items() if k not in ("weights","scale","section_profiles")},indent=2))
if __name__=="__main__":main()
