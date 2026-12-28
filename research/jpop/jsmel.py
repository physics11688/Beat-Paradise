"""Train a separate historical melody feature model on JSMel public-domain subset.
CC BY-NC 4.0 dataset, research only. No source melodies retained in outputs."""
import jsmel_score
import argparse, collections as C, hashlib, json, math, re, time, urllib.request, zipfile, io
from fractions import Fraction
from pathlib import Path
RECORD=20078158
PCS={"C":0,"D":2,"E":4,"F":5,"G":7,"A":9,"B":11}
def download(url):
    for i in range(4):
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"Beat-Paradise research/1.0"})
            with urllib.request.urlopen(req,timeout=60) as r:return r.read()
        except Exception:
            if i==3:raise
            time.sleep(2**i)
def decode(b):
    for enc in ("utf-8-sig","utf-16","cp932"):
        try:return b.decode(enc)
        except UnicodeError:pass
    raise ValueError("unrecognized text encoding")
def tokens(b):
    return [x for x in re.split(r'[\s,;\[\]"\']+',decode(b).strip()) if x]
def pitch(s):
    if s.lower()=="rest":return None
    m=re.fullmatch(r"([A-Ga-g])([#b♯♭]*)(-?\d+)",s)
    if not m:raise ValueError("unexpected note spelling: "+s)
    p=12*(int(m[3])+1)+PCS[m[1].upper()]+m[2].count("#")+m[2].count("♯")-m[2].count("b")-m[2].count("♭")
    if not 0<=p<=127:raise ValueError("MIDI register")
    return p
def duration(s):
    d=float(Fraction(s))
    if not math.isfinite(d) or not 0<d<=64:raise ValueError("duration")
    return d
def load_record():
    meta=json.loads(download(f"https://zenodo.org/api/records/{RECORD}"))
    files={};verified=[]
    for f in meta["files"]:
        name=f["key"]
        if not name.lower().endswith(".zip"):continue
        # Pin the record, check advertised checksum and size; no restricted data.
        blob=download(f"https://zenodo.org/records/{RECORD}/files/{urllib.parse.quote(name)}?download=1")
        alg,want=f["checksum"].split(":")
        if hashlib.new(alg,blob).hexdigest()!=want or len(blob)!=f["size"]:raise ValueError("checksum/size mismatch "+name)
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for member in z.infolist():
                base=Path(member.filename).name
                if re.fullmatch(r"[PD]_[A-Z]\d+\.txt",base,re.I):
                    if base in files:raise ValueError("duplicate melody file "+base)
                    files[base]=z.read(member)
        verified.append(name)
    return files,verified
def parse(files):
    result=[];rejected=[]
    for p,b in sorted(files.items()):
        if not p.startswith("P_"):continue
        try:
            d=files["D_"+p[2:]]
            pitches=[pitch(s) for s in tokens(b)];dur=[duration(s) for s in tokens(d)]
            if len(pitches)!=len(dur) or len(dur)<6:raise ValueError("length mismatch or short")
            # Preserve joint pitch-duration events including intervening rests.
            last=None;gap=0;seq=[];sig=[]
            for q,v in zip(pitches,dur):
                tick=max(1,round(v*24))
                if q is None:
                    gap+=tick;sig.append(("rest",tick));continue
                if last is not None:
                    seq.append((max(-24,min(24,q-last)),min(192,tick),min(192,gap)))
                    sig.append((q-last,tick,gap))
                else:sig.append(("first",tick,gap))
                last=q;gap=0
            if len(seq)<5:raise ValueError("few pitched events")
            result.append((p[2:-4],tuple(seq),tuple(sig)))
        except Exception as e:rejected.append((p,str(e)))
    return result,rejected
def duration_unit(data):
    """JSMel durations are fractions of a note value. A median note shorter than
    1/3 of the unit means the unit is a whole note (4 beats); otherwise a quarter
    note (1 beat). The median is reported so the choice can be checked."""
    d=sorted(a[1]/24 for _,s,_ in data for a in s)
    med=d[len(d)//2]
    return (4. if med<1/3 else 1.),med
def learn(data):
    # Full transposition-invariant sequence duplicates grouped before splitting.
    groups=C.defaultdict(list)
    for k,s,signature in data:groups[signature].append((k,s))
    grouped=sorted(groups.values(),key=lambda g:hashlib.sha256(g[0][0].encode()).hexdigest())
    train=[x for i,g in enumerate(grouped) if i%5!=0 for x in g]
    test=[x for i,g in enumerate(grouped) if i%5==0 for x in g]
    # Independent baseline vs joint interval-duration-rest feature model, not a generator.
    joint=C.Counter(a for _,s in train for a in s); parts=[C.Counter(a[i] for _,s in train for a in s) for i in range(3)]
    total=sum(joint.values());K=[49,193,193];alpha=.1
    def independent(a):
        return math.prod((p[v]+alpha)/(total+alpha*k) for v,p,k in zip(a,parts,K))
    vals=[]
    for _,s in test:
        for a in s:
            p=independent(a);q=(joint[a]+100*p)/(total+100)
            vals.append((-math.log2(p),-math.log2(q)))
    n=len(vals);unit,median_units=duration_unit(data)
    # Pitch contour: P(interval | previous interval) vs P(interval), held out.
    cpairs=C.Counter(x for _,s in train for x in jsmel_score.contour_pairs(s,unit));after=C.Counter()
    for (a,_),v in cpairs.items():after[a]+=v
    uni=parts[0];cv=[]
    for _,s in test:
        for a,b in jsmel_score.contour_pairs(s,unit):
            p=(uni[b]+alpha)/(total+alpha*K[0]);q=(cpairs[(a,b)]+jsmel_score.CONTOUR_MIX*p)/(after[a]+jsmel_score.CONTOUR_MIX)
            cv.append((-math.log2(p),-math.log2(q)))
    # Scorer for composition (jsmel_score.py): same model, refit on every usable
    # melody after the held-out numbers above are computed. Counts only, no melodies.
    every=[a for _,s,_ in data for a in s];alln=C.Counter(every)
    scorer=dict(melodies=len(data),events=len(every),alpha=alpha,mix=100,alphabet_sizes=K,
                duration_unit_beats=unit,median_duration_in_units=median_units,
                marginals=[{str(k):v for k,v in C.Counter(a[i] for a in every).items()} for i in range(3)],
                joint=[[*a,v] for a,v in sorted(alln.items())],
                contour_pairs=[[a,b,v] for (a,b),v in sorted(C.Counter(x for _,s,_ in data for x in jsmel_score.contour_pairs(s,unit)).items())])
    return dict(scorer=scorer,train_melodies=len(train),heldout_melodies=len(test),duplicate_groups=len(data)-len(grouped),
                training_events=total,heldout_events=n,independent_bits_per_event=sum(x for x,y in vals)/n,
                joint_bits_per_event=sum(y for x,y in vals)/n,
                interval_bits_per_note=sum(x for x,y in cv)/len(cv),contour_bits_per_note=sum(y for x,y in cv)/len(cv),
                marginal_features=[{str(k):v for k,v in p.items()} for p in parts],
                joint_supported_features=[{"interval":a[0],"duration_ticks24":a[1],"rest_ticks24":a[2],"count":v} for a,v in joint.items() if v>=3],
                limitation="JSMel public-domain subset of songs familiar in Japan, not a modern J-pop corpus; no chords/form/lyrics; joint distribution is for candidate evaluation only.")
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--minimum",type=int,default=500);a=p.parse_args()
    files,verified=load_record();songs,rejected=parse(files)
    print("Pitch/duration files:",len(files),"songs:",len(songs),"rejected:",rejected)
    if len(songs)<a.minimum:raise SystemExit("insufficient verified JSMel melodies")
    r=dict(source="JSMel public-domain subset, Matsunaga et al. 2026, CC BY-NC 4.0",record=RECORD,verified_archives=verified,usable_melodies=len(songs),rejected=rejected,model=learn(songs))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2))
    print("scorer: duration unit",r["model"]["scorer"]["duration_unit_beats"],"beats; median note",r["model"]["scorer"]["median_duration_in_units"],"units")
    print(json.dumps({k:v for k,v in r["model"].items() if not isinstance(v,(list,dict))},ensure_ascii=False,indent=2))
if __name__=="__main__":
    import urllib.parse
    main()
