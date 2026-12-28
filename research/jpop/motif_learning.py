"""Learn recurrence vs contrasting sections from RWC AIST structural labels.
Research-only. Pair labels are structural proxies, not expert phrase-similarity judgments."""
import argparse, collections as C, hashlib, itertools, json, math
from pathlib import Path
import numpy as np
from train import rows,parse_midi
from sections_learning import section_labels,role
FEATURES=("interval_edit_similarity","contour_edit_similarity","metrical_ioi_edit_similarity","interval_trigram_overlap","joint_trigram_overlap","relative_pitch_contour","duration_hist_similarity","note_count_ratio","register_change_abs","range_change_abs")
def edit(a,b):
    if len(a)<len(b):a,b=b,a
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nd=[i]
        for j,y in enumerate(b,1):nd.append(min(nd[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=nd
    return 1-d[-1]/max(len(a),len(b),1)
def grams(a,k=3):return set(tuple(a[i:i+k]) for i in range(len(a)-k+1))
def jac(a,b):
    union=a|b
    return len(a&b)/len(union) if union else 0.
def quant(x,scale=4):return tuple(np.rint(np.asarray(x)*scale).astype(int))
def features(a,b):
    pa,ta,da=a["p"],a["t"],a["d"];pb,tb,db=b["p"],b["t"],b["d"]
    ia=tuple(np.diff(pa));ib=tuple(np.diff(pb))
    ra=quant(np.diff(ta));rb=quant(np.diff(tb))
    ha=np.bincount(np.clip(np.rint(da*4).astype(int),0,32),minlength=33)/len(da)
    hb=np.bincount(np.clip(np.rint(db*4).astype(int),0,32),minlength=33)/len(db)
    # shape sampled at normalized progress, centered by first note for transpositions.
    x=np.linspace(0,1,16);aa=np.interp(x,np.linspace(0,1,len(pa)),pa-pa[0]);bb=np.interp(x,np.linspace(0,1,len(pb)),pb-pb[0])
    return np.array([edit(ia,ib),edit(tuple(np.sign(ia)),tuple(np.sign(ib))),edit(ra,rb),
         jac(grams(ia),grams(ib)),jac(grams(tuple(zip(ia,ra))),grams(tuple(zip(ib,rb)))),
         1/(1+np.mean(abs(aa-bb))),1-.5*np.sum(abs(ha-hb)),min(len(pa),len(pb))/max(len(pa),len(pb)),
         abs(np.median(pa)-np.median(pb)),abs(np.ptp(pa)-np.ptp(pb))],dtype=float)
def key(a):return (tuple(np.diff(a["p"])),quant(np.diff(a["t"])))
def corpus(rwc,chorus):
    mapping=C.defaultdict(list)
    for m in rows(rwc/"metadata_mapping_vocals.csv"):mapping[m["RWCID"]].append(m)
    songs=[];errors=[]
    for m in rows(rwc/"metadata.csv"):
        k=m["RWCID"]
        if m["CollID"]!="P" or m["GenreSub"]!="J-pop":continue
        path=rwc/"MIDI_aligned"/(k+".mid")
        if not path.exists():continue
        try:
            maps=mapping[k]
            if not maps or any("instead of the  main vocal" in x["comment"] for x in maps):raise ValueError("uncertain vocal mapping")
            main=maps[0];target=main["MIDITrackName"].strip().lower();idx=int(main["MIDITrackNo"])
            tracks=parse_midi(path);ids=[i for i in (idx,idx-1) if 0<=i<len(tracks) and tracks[i][0].strip().lower()==target]
            if not ids:ids=[i for i,(name,_) in enumerate(tracks) if name.strip().lower()==target]
            if len(ids)!=1:raise ValueError("ambiguous vocal track")
            notes=tracks[ids[0]][1]; starts=np.array([n[0] for n in notes]);bt=np.array([float(b["t"]) for b in rows(rwc/"beats"/(k+".csv"))])
            def beat(t):return float(np.interp(t,bt,np.arange(len(bt))))
            secs=section_labels(chorus/("RM-P"+k[-3:]+".CHORUS.TXT"));out=[]
            for a,b,label in secs:
                if role(label) not in ("verse","chorus","bridge","pre-chorus","post-chorus"):continue
                if beat(b)-beat(a)<6:continue
                lo,hi=np.searchsorted(starts,[a-.04,b-.04]);ns=notes[lo:hi]
                if not 8<=len(ns)<=120:continue
                if any(x[1]>y[0]+.08 for x,y in zip(ns,ns[1:])):continue
                out.append({"label":label,"role":role(label),"p":np.array([p for s,e,p in ns]),"t":np.array([beat(s)-beat(a) for s,e,p in ns]),"d":np.array([max(.01,beat(e)-beat(s)) for s,e,p in ns])})
            pairs=[]
            for i,a in enumerate(out):
                positives=[(j,b) for j,b in enumerate(out) if j>i and a["label"]==b["label"]]
                for j,b in positives:
                    va=features(a,b)
                    exact=key(a)==key(b)
                    negs=[(n,c) for n,c in enumerate(out) if n not in (i,j) and c["label"]!=a["label"] and key(a)!=key(c)]
                    if not negs:continue
                    # Match sequence length; same broad role first to force substantive differences.
                    same=[(n,c) for n,c in negs if c["role"]==a["role"] and min(len(a["p"]),len(c["p"]))/max(len(a["p"]),len(c["p"]))>=.7]
                    possible=same or negs
                    n,c=min(possible,key=lambda z:(abs(math.log(len(z[1]["p"])/len(a["p"]))),z[0]))
                    pairs.append((va,features(a,c),exact,bool(same)))
            if pairs:songs.append({"id":k,"artist":m["Artist"],"pairs":pairs})
            else:errors.append((k,"no comparable recurrent sections"))
        except Exception as e:errors.append((k,str(e)))
    return songs,errors
def fit(songs):
    artists=sorted({a["artist"] for a in songs},key=lambda x:hashlib.sha256(x.encode()).hexdigest())
    held=set(artists[:max(1,len(artists)//5)]);tr=[x for x in songs if x["artist"] not in held];te=[x for x in songs if x["artist"] in held]
    train=[p for s in tr for p in s["pairs"]];test=[p for s in te for p in s["pairs"]]
    # Exclude exact same relative sequence from learning. Recurrence model must recognize variants.
    train_non=[p for p in train if not p[2]]
    if len(train_non)<10:raise ValueError("insufficient nonexact recurrence pairs")
    X=np.array([a-b for a,b,_,_ in train_non]);scale=np.maximum(np.std(X,axis=0),.02);Z=X/scale;w=np.zeros(Z.shape[1])
    for _ in range(400):
        g=-(Z.T@(1/(1+np.exp(np.clip(Z@w,-40,40)))))/len(Z)+.03*w;w-=.12*g
    def evaluate(seq):
        if not seq:return {"n":0,"accuracy":None}
        x=np.array([a-b for a,b,_,_ in seq])
        return {"n":len(seq),"accuracy":float(np.mean(x/scale@w>0))}
    return dict(train_songs=len(tr),heldout_songs=len(te),artists=len(artists),training_pairs=len(train_non),excluded_exact_training_pairs=len(train)-len(train_non),
        heldout_all=evaluate(test),heldout_nonexact=evaluate([z for z in test if not z[2]]),heldout_hard_nonexact=evaluate([z for z in test if not z[2] and z[3]]),
        feature_names=FEATURES,weights=w.tolist(),scale=scale.tolist(),
        training_positive_median=dict(zip(FEATURES,np.median([a for a,b,e,h in train_non],axis=0))),
        training_negative_median=dict(zip(FEATURES,np.median([b for a,b,e,h in train_non],axis=0))),
        limitation="Same section label is a recurrence proxy, not ground-truth motif identity. Matched contrasting sections can share themes. No original note sequences in model outputs; no autonomous song generation.")
def main():
    p=argparse.ArgumentParser();p.add_argument("--rwc",type=Path,required=True);p.add_argument("--chorus",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--minimum",type=int,default=40);a=p.parse_args()
    s,errors=corpus(a.rwc,a.chorus)
    if len(s)<a.minimum:raise ValueError(f"only {len(s)} usable songs")
    r={"source":"RWC 2.0 and AIST annotation, research-only","songs":len(s),"rejected":errors,"model":fit(s)}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2))
    print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
