"""Learning J-pop harmonic/section profiles with held-out artist groups.
RWC and AIST research-only sources. Output aggregated features, never source sequences."""
import argparse,bisect,collections as C,hashlib,json,math,re
from pathlib import Path
import numpy as np
from train import rows,PCS,extract,SECTIONS

def section_labels(path):
    seq=[]
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        m=re.fullmatch(r'\s*(\d+)\s+(\d+)\s+"([^"]+)"\s*',line)
        if m:
            a,b=float(m[1])/100,float(m[2])/100
            if b>a:seq.append((a,b,m[3].lower()))
    return seq
def role(label):
    for name in ("pre-chorus","post-chorus","intro","verse","chorus","bridge","ending"):
        if label.startswith(name):return name
    return "other"
def parse_chord(s):
    m=re.fullmatch(r"([A-G])([#b]*):([^/]+)(?:/(.*))?",s)
    if not m:return None
    r=(PCS[m[1]]+m[2].count("#")-m[2].count("b"))%12
    # Keep observed chord quality as written, including sevenths/extensions.
    return (r,m[3],m[4] or "")
def qgroup(q):
    if q.startswith(("maj","6")):return "major"
    if q.startswith("min"):return "minor"
    if q.startswith(("dim","hdim")):return "diminished"
    if q.startswith("aug"):return "augmented"
    if q.startswith("sus"):return "suspended"
    if q in ("7","9","11","13") or q.startswith(("7(","9(")):return "dominant"
    return "other"
def beat_pos(t,beats):
    return float(np.interp(t,beats,np.arange(len(beats))))
def events_for_song(meta,rwc,chorus):
    k=meta["RWCID"]
    b=rows(rwc/"beats"/(k+".csv"));bt=np.array([float(r["t"]) for r in b])
    c=rows(rwc/"chords"/(k+".csv"))
    sec=section_labels(chorus/("RM-P"+k[-3:]+".CHORUS.TXT"))
    st=[x[0] for x in sec]
    def section_at(t):
        i=bisect.bisect_right(st,t)-1
        return role(sec[i][2]) if i>=0 and t<sec[i][1] else "other"
    out=[]; prev=None; durations=[]; quality=C.Counter(); durations_by_section=C.defaultdict(list)
    progressions=[]; chunk=[]
    for row in c:
        a,z=float(row["t_start"]),float(row["t_end"])
        chord=parse_chord(row["chord"])
        if chord is None:
            prev=None;chunk=[];continue
        r,q,bass=chord;section=section_at((a+z)/2)
        dur=max(0,beat_pos(z,bt)-beat_pos(a,bt));quality[q]+=1
        # Conditions retain previous quality, phrase region and actual harmonic rhythm.
        durations_by_section[section].append(dur)
        if prev is not None:
            rootmove=(r-prev[0])%12
            target=(rootmove,qgroup(q))
            ctx=(section,qgroup(prev[1]))
            out.append((ctx,target))
            chunk.append((rootmove,qgroup(q)))
            if len(chunk)>=3:progressions.append(tuple(chunk[-3:]))
        prev=chord
    return dict(id=k,artist=meta["Artist"],tempo=float(meta["Tempo"]),events=out,structure=sec,
                qualities=quality,durations=durations_by_section,progressions=progressions)
def prob(counter,k,base,prior):
    return (counter[k]+prior*base)/(sum(counter.values())+prior)
def fit(data,windows):
    artists=sorted({x["artist"] for x in data},key=lambda x:hashlib.sha256(x.encode()).hexdigest())
    held=set(artists[:max(1,len(artists)//5)])
    tr=[x for x in data if x["artist"] not in held];te=[x for x in data if x["artist"] in held]
    global_c=C.Counter(); contexts=C.defaultdict(C.Counter); sections=C.defaultdict(C.Counter); previous=C.defaultdict(C.Counter)
    quality=C.Counter(); lengths=C.defaultdict(list); section_lengths=C.defaultdict(list); struct=C.Counter(); motifs={};fourgrams=C.Counter()
    for song in tr:
        global_c.update(t for c,t in song["events"])
        for ctx,t in song["events"]:
            contexts[ctx][t]+=1;sections[ctx[0]][t]+=1;previous[ctx[1]][t]+=1
        quality.update(song["qualities"])
        for s,ds in song["durations"].items():lengths[s].extend(ds)
        fourgrams.update(set(song["progressions"]))
        for a,b,s in song["structure"]:
            section_lengths[role(s)].append(b-a)
        for a,b in zip(song["structure"],song["structure"][1:]):
            struct[(role(a[2]),role(b[2]))]+=1
    # Proper smoothed global vs section-conditioned probability on novel artists.
    space=[(m,q) for m in range(12) for q in ("major","minor","dominant","diminished","augmented","suspended","other")]
    total=sum(global_c.values());scores=[];by_section=C.defaultdict(list)
    for song in te:
        for ctx,k in song["events"]:
            base=(global_c[k]+.5)/(total+.5*len(space))
            pprev=prob(previous[ctx[1]],k,base,40)
            psection=prob(sections[ctx[0]],k,base,40)
            both=prob(contexts[ctx],k,(pprev+psection)/2,25)
            v=(-math.log2(base),-math.log2(pprev),-math.log2(both));scores.append(v);by_section[ctx[0]].append(v)
    wmap=C.defaultdict(lambda:C.defaultdict(list))
    train_ids={x["id"] for x in tr}
    for w in windows:
        if w["song"] in train_ids:
            wmap[w["song"]][w["section"]].append(w["register"])
    rise=[np.median(v["chorus"])-np.median(v["verse"]) for v in wmap.values() if v.get("chorus") and v.get("verse")]
    def stat(a):return {"count":len(a),"median":float(np.median(a)),"p25":float(np.percentile(a,25)),"p75":float(np.percentile(a,75))}
    return dict(train_songs=len(tr),heldout_songs=len(te),artists=len(artists),train_chord_changes=total,
         heldout_chord_changes=len(scores),bits_per_event=dict(zip(("global","prev_quality","section_and_prev_quality"),np.mean(scores,axis=0))),
         heldout_by_section={k:dict(n=len(v),global_bits=float(np.mean(v,axis=0)[0]),conditioned_bits=float(np.mean(v,axis=0)[2])) for k,v in by_section.items()},
         harmonic_rhythm_beats={s:stat(v) for s,v in lengths.items() if v},
         section_duration_seconds={s:stat(v) for s,v in section_lengths.items() if v},
         section_transitions={a+" -> "+b:n for (a,b),n in struct.items()},
         section_register_chorus_minus_verse_semitones=stat(rise) if rise else None,
         chord_qualities=dict(quality),common_relative_four_chord_patterns=[{"movements_and_types":k,"songs":n} for k,n in fourgrams.most_common(100) if n>=3],
         aggregated_section_quality_model=[{"section":c[0],"previous_quality":c[1],"root_distance":t[0],"next_quality":t[1],"count":v} for c,d in contexts.items() for t,v in d.items() if v>=3],
         limitation="Heldout chord-event likelihood, not free musical generation. Chord roots are relative to preceding chord, no assumed global key. Annotation section labels are not identical to Japanese A/B-mel conventions. Repeated source sections not copied.")
def main():
    p=argparse.ArgumentParser();p.add_argument("--rwc",type=Path,required=True);p.add_argument("--chorus",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--minimum",type=int,default=60);a=p.parse_args()
    data=[];errors=[]
    for m in rows(a.rwc/"metadata.csv"):
        if m["CollID"]!="P" or m["GenreSub"]!="J-pop":continue
        if not (a.rwc/"chords"/(m["RWCID"]+".csv")).exists():continue
        try:
            s=events_for_song(m,a.rwc,a.chorus)
            if len(s["events"])<10:raise ValueError("few annotated chord events")
            data.append(s)
        except Exception as e:errors.append((m["RWCID"],str(e)))
    if len(data)<a.minimum:raise ValueError("insufficient songs")
    windows,win_stats=extract(a.rwc,a.chorus)
    r=dict(source="RWC 2.0 annotations and AIST archive, research-only",songs=len(data),rejected=errors,model=fit(data,windows),melody_window_songs=win_stats["usable_songs"])
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2,ensure_ascii=False))
    print(json.dumps({**{k:v for k,v in r.items() if k!="model"},"model":{k:v for k,v in r["model"].items() if k not in ("common_relative_four_chord_patterns","aggregated_section_quality_model","section_transitions","chord_qualities")}},indent=2,ensure_ascii=False))
if __name__=="__main__":main()
