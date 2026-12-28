#!/usr/bin/env python3
"""Independent perceptual-tension and score-form learning experiment.

Human continuous ratings are the target, not self-invented activity labels.
Separate formal-section labels from perceptual tension. No generator changes
or claims of learned artistic quality. No source recordings redistributed.
"""
import argparse, concurrent.futures, csv, json, math, re, subprocess, urllib.request
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d
from scipy.io import wavfile
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
import joblib

TENSE="https://raw.githubusercontent.com/vivienbarchet/TenseMusic/0e704c7bdb06fec2144477f7e35004931dd038ef/"
NAMES="Ades Bach Bartok Beethoven Beethoven_1 Beethoven_2 Beethoven_3 Beethoven_4 Bizet Chopin Chopin_1 Desprez Dvorak Faure Glass Holst Ligeti Liszt Liszt_1 Mendelssohn Mendelssohn_Symphony Mozart Mozart_1 Paert Ravel Revueltas Rossini SaintSaens Schoenberg Schoenberg_1 Schoenberg_2 Schubert Still Stravinsky Webern Xunfa brahms schubert_song".split()
S3="f845a46314fc603259bbe9bdf773a7bb2d235295"

def download(url,path):
    if path.exists() and path.stat().st_size>0:return
    path.parent.mkdir(parents=True,exist_ok=True)
    import time
    for i in range(3):
        try:
            with urllib.request.urlopen(url,timeout=90) as r: data=r.read()
            tmp=path.with_suffix(path.suffix+".part");tmp.write_bytes(data);tmp.replace(path);return
        except Exception:
            if i==2:raise
            time.sleep(2**i)

def get_tense(root):
    pairs=[(TENSE+f"{folder}/{n}.{ext}",root/f"{folder}/{n}.{ext}") for n in NAMES for folder,ext in (("data_raw","csv"),("music_files","wav"))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda q:download(*q),pairs))

def zscore(a,axis=0):
    return (a-np.mean(a,axis=axis,keepdims=True))/np.maximum(np.std(a,axis=axis,keepdims=True),1e-6)
def corr(a,b):
    if len(a)<3 or np.std(a)<1e-8 or np.std(b)<1e-8:return 0.
    return float(np.corrcoef(a,b)[0,1])
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def audio_features(path):
    # Low-cost audio descriptors, NOT an implementation of TenseMusic.
    # Four quarter-second FFT frames per second; all history is causal.
    rate,x=wavfile.read(path)
    if np.issubdtype(x.dtype,np.integer):
        if x.dtype==np.uint8:x=(x.astype(np.float32)-128)/128
        else:x=x.astype(np.float32)/max(abs(np.iinfo(x.dtype).min),np.iinfo(x.dtype).max)
    else:x=x.astype(np.float32)
    if x.ndim>1:x=x.mean(axis=1)
    g=math.gcd(rate,16000);x=signal.resample_poly(x,16000//g,rate//g)
    duration=len(x)/16000;hop=4000;n=len(x)//hop
    assert n>=16
    a=x[:n*hop].reshape(n,hop);amp=np.sqrt(np.mean(a*a,1))
    p=np.abs(np.fft.rfft(a*np.hanning(hop)[None],n=4096))**2
    freq=np.fft.rfftfreq(4096,1/16000);p=p[:,1:];freq=freq[1:]
    mass=p.sum(1)+1e-12;prob=p/mass[:,None]
    # onset proxy from positive spectral changes, pitch-class proxy from
    # spectral peaks, not estimated symbolic notes or harmonic labels.
    flux=np.r_[0,np.maximum(np.diff(np.sqrt(prob),axis=0),0).sum(1)]
    centroid=prob@freq
    peak=(p[:,1:-1]>p[:,:-2])&(p[:,1:-1]>=p[:,2:])
    midi=np.rint(69+12*np.log2(freq[1:-1]/440)).astype(int)
    band=(freq[1:-1]>=55)&(freq[1:-1]<=3000)
    pp=np.sqrt(p[:,1:-1])*peak*band[None]
    ch=np.stack([pp[:,midi%12==i].sum(1) for i in range(12)],1)
    ch=ch/np.maximum(ch.sum(1,keepdims=True),1e-8)
    pitch=(pp@midi)/np.maximum(pp.sum(1),1e-8)
    theta=2*np.pi*(np.arange(12)*7%12)/12
    fifth=ch@np.stack([np.cos(theta),np.sin(theta)],1)
    movement=np.r_[0,np.linalg.norm(np.diff(fifth,axis=0),axis=1)]
    # Spectral flatness and fifth-space dispersion are proxies only.
    flat=np.exp(np.mean(np.log(prob+1e-12),1))/np.maximum(prob.mean(1),1e-12)
    basic=np.column_stack([np.log(amp+1e-6),flux,np.log1p(centroid),pitch,flat,
        1-np.linalg.norm(fifth,axis=1),movement])
    # Aggregate to one-second bins; use half-second centers only for rating
    # alignment, and trailing windows for temporal prediction.
    m=n//4
    return basic[:4*m].reshape(m,4,-1).mean(1),ch[:4*m].reshape(m,4,12).mean(1),duration

def temporal(b,c):
    # A model learns which multi-scale trends matter. Neither increase in
    # density nor ascending register is declared to be tension.
    b=zscore(b);c=unit(c);n=len(b);out=[b]
    for width in (2,4,8,16):
        avg=[];slope=[];previous=[];agreement=[];tonal=[];repeat=[]
        for t in range(n):
            a=max(0,t-width+1);u=b[a:t+1];v=b[max(0,a-width):a]
            d=u[-1]-u[0];old=v[-1]-v[0] if len(v)>1 else np.zeros(b.shape[1])
            avg.append(u.mean(0));slope.append(d/max(1,len(u)-1))
            previous.append(old/max(1,len(v)-1))
            agreement.append(d*old)
            context=c[max(0,a-width):a]
            tonal.append(float(1-np.dot(unit(c[a:t+1].mean(0)),unit(context.mean(0)))) if len(context) else 0.)
            # recurrence against preceding nonoverlapping windows only
            q=c[a:t+1];k=len(q);matches=[]
            for l in range(max(0,a-32),a-k+1,2):
                matches.append(float(np.mean(np.sum(q*c[l:l+k],axis=1))))
            repeat.append(max(matches,default=0.))
        out.extend([np.array(avg),np.array(slope),np.array(previous),np.array(agreement),np.array(tonal)[:,None],np.array(repeat)[:,None]])
    return np.concatenate(out,1)

def ratings(path,n,duration):
    # Raw study ratings: time in seconds, one column per listener.
    raw=np.genfromtxt(path,delimiter=",",names=True,dtype=None,encoding="utf-8",invalid_raise=True)
    t=np.asarray(raw["time"],float);cols=[k for k in raw.dtype.names if re.fullmatch(r"rating\d+",k)]
    values=[];valid=[]
    for k in cols:
        y=np.asarray(raw[k],float);ok=np.isfinite(y)&np.isfinite(t)
        if ok.sum()<100 or np.std(y[ok])<1e-6:continue
        y=(y[ok]-np.mean(y[ok]))/np.std(y[ok])
        values.append(np.interp(np.arange(n)+.5,t[ok],y,left=np.nan,right=np.nan));valid.append(int(ok.sum()))
    assert len(values)>=5
    last=float(np.nanmax(t))
    # No temporal warping to fit the labels. Exclude grossly misaligned
    # recordings rather than silently stretching the listener trace.
    if abs(last-duration)>max(3.,duration*.06):raise ValueError(f"duration mismatch audio={duration:.3f} ratings={last:.3f}")
    a=np.array(values);count=np.isfinite(a).sum(0);keep=count>=max(5,len(a)//2)
    y=np.zeros(n);y[keep]=np.nanmean(a[:,keep],axis=0)
    return y,keep,dict(listeners=len(a),audio_seconds=duration,rating_seconds=last,usable_seconds=int(keep.sum()))

def composer(n):
    n=n.lower()
    if n.startswith("mendelssohn"):return "mendelssohn"
    if n.startswith("schubert"):return "schubert"
    return n.split("_")[0]

def fit_audio(root,out):
    get_tense(root);rows=[];excluded=[]
    for name in NAMES:
        try:
            b,c,d=audio_features(root/"music_files"/(name+".wav"))
            y,m,meta=ratings(root/"data_raw"/(name+".csv"),len(b),d)
            f=temporal(b,c);static=zscore(b)
            # Precommitted controls: instantaneous model, onset-only, and
            # the same temporal architecture trained with destroyed order.
            perm=np.random.default_rng(7201+len(rows)).permutation(len(b));undo=np.argsort(perm)
            shuffle=temporal(b[perm],c[perm])[undo]
            rows.append(dict(name=name,composer=composer(name),y=y[m],features=[f[m],static[m],static[m,1:2],shuffle[m]],meta=meta))
        except (ValueError,AssertionError) as e:
            excluded.append(dict(name=name,reason=str(e)))
    assert len(rows)>=24,excluded
    groups=np.array([r["composer"] for r in rows]);models=["temporal","instantaneous","onset_only","shuffled_context"]
    records=[]
    def fit(ids,k):
        x=np.concatenate([rows[i]["features"][k] for i in ids]);y=np.concatenate([rows[i]["y"] for i in ids])
        # Fixed regularization, no hyperparameter choice on test clips.
        return make_pipeline(StandardScaler(),Ridge(alpha=80.)).fit(x,y)
    for fold,(tr,te) in enumerate(GroupKFold(n_splits=5).split(rows,groups=groups)):
        assert not set(groups[tr])&set(groups[te])
        nets=[fit(tr,k) for k in range(4)]
        for i in te:
            r=rows[i];y=r["y"];pred=[m.predict(r["features"][k]) for k,m in enumerate(nets)]
            # Report shape correlation and correlation of 3-second change.
            # No cherry-picking peak cases or selecting on the holdout.
            row=dict(name=r["name"],composer=r["composer"],fold=fold,**r["meta"])
            row["correlation"]={k:corr(y,p) for k,p in zip(models,pred)}
            row["change_correlation"]={k:corr(y[3:]-y[:-3],p[3:]-p[:-3]) for k,p in zip(models,pred)}
            records.append(row)
    summary={m:dict(mean_correlation=float(np.mean([r["correlation"][m] for r in records])),
                    mean_change_correlation=float(np.mean([r["change_correlation"][m] for r in records]))) for m in models}
    result=dict(source_commit=TENSE.split("/")[-2],clips=len(rows),excluded=excluded,summary=summary,heldout=records,
                note="Within-clip standardization is offline; separate from a real-time listener model. Different descriptors from published TenseMusic.")
    (out/"listener-validation.json").write_text(json.dumps(result,indent=2))
    print("LISTENER VALIDATION",json.dumps({k:result[k] for k in ("clips","excluded","summary")}),flush=True)
    model=fit(range(len(rows)),0);joblib.dump(model,out/"listener-tension.joblib")
    return model,result

def read_csv(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def role(s):
    s=s.lower().replace("devrlopment","development")
    for i,v in enumerate(("exposition","development","recapitulation")):
        if v in s:return i
    return -1

def score_rows(root):
    # The S3 analyst's section labels are targets. No time position,
    # section labels, or theme strings enter the classifier as features.
    result=[];audit=[]
    for d in sorted(root.glob("*")):
        p=d/"annotations";fp=p/"form/form_analysis.csv";hp=p/"form/harmony.csv"
        if not fp.exists() or not hp.exists():continue
        phrases=read_csv(fp);har=read_csv(hp)
        notes=[]
        for f in (p/"note").glob("*.csv"):
            if any(s in f.stem.lower() for s in ("timp","drum","cymbal","percussion","triangle")):continue
            for row in read_csv(f):
                try:
                    a=float(row["onset"]);b=float(row["offset"]);v=int(float(row["midi_number"]))
                    if 0<=v<=127 and b>a:notes.append((a,b,v))
                except (ValueError,KeyError):continue
        if not notes:continue
        note=np.array(notes);note=note[np.argsort(note[:,0])]
        on=note[:,0];off=note[:,1];pitch=note[:,2].astype(int)
        features=[];chromas=[];past=[];labels=[];themes=[]
        for row in phrases:
            try:a=float(row["phrase onset"]);b=float(row["phrase offset"])
            except (ValueError,KeyError):continue
            if b<=a:continue
            hit=(on<b)&(off>a);onset=(on>=a)&(on<b);v=pitch[hit]
            if not len(v):continue
            weights=np.maximum(0,np.minimum(off[hit],b)-np.maximum(on[hit],a))
            c=unit(np.bincount(v%12,weights=weights,minlength=12))
            h=[x for x in har if a<=float(x["onset"])<b]
            k=[x["key"] for x in h];rn=[x["roman number"] for x in h]
            changes=sum(x!=y for x,y in zip(k,k[1:]))
            harm_changes=sum(x!=y for x,y in zip(rn,rn[1:]))
            # Prior thematic recurrence proxy: transposition-invariant
            # pitch-class similarity, not the human theme labels.
            sims=[max(float(np.dot(c,np.roll(old,j))) for j in range(12)) for old in chromas]
            f=np.array([math.log1p(b-a),math.log1p(onset.sum()/(b-a)),
                np.mean(v),np.ptp(v),math.log1p(weights.sum()/(b-a)),
                len(h)/(b-a),changes/(b-a),harm_changes/(b-a),
                len(set(k)),len(set(rn)),max(sims,default=0.),
                sims[-1] if sims else 0.])
            # Relative register and density in context; never feed elapsed
            # position or actual thematic annotation to the classifier.
            base=np.mean(past[-4:],0) if past else f
            x=np.r_[f,f-base]
            chromas.append(c);past.append(f)
            y=role(row["section"])
            if y>=0:
                features.append(x);labels.append(y);themes.append(row["theme"])
        if features:
            result.extend((d.name[:2],d.name,x,y) for x,y in zip(features,labels))
            audit.append(dict(movement=d.name,phrase_count=len(labels),counts=np.bincount(labels,minlength=3).tolist(),annotated_themes=len(set(themes))))
    return result,audit

def fit_form(root,out):
    src=root/"s3"
    if not src.exists():
        subprocess.run(["git","clone","--filter=blob:none","--no-checkout","https://github.com/iis-mctl/mctl-symphony-dataset",str(src)],check=True)
        subprocess.run(["git","-C",str(src),"sparse-checkout","init","--cone"],check=True)
        subprocess.run(["git","-C",str(src),"sparse-checkout","set","symbolic_symphony_set"],check=True)
        subprocess.run(["git","-C",str(src),"checkout","--detach",S3],check=True)
    rows,audit=score_rows(src/"symbolic_symphony_set")
    assert rows
    groups=np.array([a for a,b,x,y in rows]);x=np.stack([x for a,b,x,y in rows]);y=np.array([y for a,b,x,y in rows])
    assert len(set(groups))>=2 and set(y)=={0,1,2}
    results=[]
    for g in sorted(set(groups)):
        tr=groups!=g;te=~tr
        if len(set(y[tr]))<3:continue
        nets=[make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",C=.3)).fit(x[tr,:k],y[tr]) for k in (12,24)]
        results.append(dict(heldout_composer=g,n=int(te.sum()),instantaneous=float(balanced_accuracy_score(y[te],nets[0].predict(x[te,:12]))),
                            contextual=float(balanced_accuracy_score(y[te],nets[1].predict(x[te]))),
                            confusion=confusion_matrix(y[te],nets[1].predict(x[te]),labels=[0,1,2]).tolist()))
    assert results
    net=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",C=.3)).fit(x,y)
    joblib.dump(net,out/"formal-role.joblib")
    report=dict(source_commit=S3,labels=["exposition","development","recapitulation"],movement_audit=audit,
                phrases=len(rows),heldout=results,note="Section-role classification only, not a climax or tension label. S3 small corpus. Score descriptors and chroma recurrence are imperfect proxies.")
    (out/"formal-validation.json").write_text(json.dumps(report,indent=2))
    print("FORM VALIDATION",json.dumps(report),flush=True)
    return report

def audition(model,inputs,out):
    reports=[]
    for root in inputs:
        for f in sorted((root/"audio").glob("*.mp3")):
            # No source performance tracks in outputs.
            tmp=out/"tmp.wav"
            subprocess.run(["ffmpeg","-loglevel","error","-y","-i",str(f),"-ac","1","-ar","16000",str(tmp)],check=True)
            b,c,d=audio_features(tmp);tmp.unlink()
            pred=model.predict(temporal(b,c))
            reports.append(dict(source=root.name,track=f.stem,seconds=np.arange(len(pred)).tolist(),
                                predicted_tension=pred.tolist(),onset_proxy=zscore(b)[:,1].tolist(),
                                note="Out-of-domain synthetic audio; descriptive prediction only, not a listening test."))
    (out/"generated-audio-diagnostic.json").write_text(json.dumps(reports,indent=2))
    print("GENERATED AUDIO DIAGNOSTIC",len(reports),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,default=Path("development-data"));p.add_argument("--out",type=Path,default=Path("development-study"));p.add_argument("--audition",type=Path,nargs="*",default=[]);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);a.data.mkdir(parents=True,exist_ok=True)
    model,r=fit_audio(a.data/"tense",a.out);fit_form(a.data,a.out);audition(model,a.audition,a.out)
    print("PASS: empirical listener ratings and expert score-form labels trained and tested separately; no generator modification",flush=True)
if __name__=="__main__":main()
