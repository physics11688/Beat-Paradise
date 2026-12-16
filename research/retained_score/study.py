#!/usr/bin/env python3
"""Trial 18: frozen accepted composer + learned whole-score compatibility.
The adapter is a candidate ranker, not a replacement note generator.
"""
import argparse, copy, hashlib, json, math, random, shutil, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research/history"))
from curriculum import read_tsv,num,get_source,work_group
sys.path.insert(0,str(ROOT/"research/symphony"))
from lines import Lines,RES,s3_checkout,read,PERC
from audition import STYLES,load_base,raster,generate,stats,score,render,N,STEP
NEW=[("late","liszt_pelerinage","f1cfd308adba5763aad3a18885eac48d42449fc4"),
     ("late","wagner_overtures","fe316b6ce8ba1e5f5ee01a01b323f3d13a876382"),
     ("impression","debussy_suite_bergamasque","322ece590e536924308a551a69d9c1520248d3d5"),
     ("impression","ravel_piano","5a97ccee5383a87dc38688733a59dba499ef44d9")]
WINDOW=64
SHIFTS=(-8,-4,4,8,-16,16)
STAGE=("foundation","late","impression")
# Represent all pitches and onsets within three register bands. No highest-note
# truncation or chord reduction. Three bands are not claims of voice identity.
# Pitch-class channels per band give transposition-relative context; absolute
# pitch channels preserve register. Same representation for all styles.
def band(p):return 0 if p<55 else 1 if p<70 else 2
def raster_events(notes):
    n=max((b for a,b,p in notes),default=0)
    if n<WINDOW+32:return None
    # Clip pathological parse results rather than allocate unbounded memory.
    if n>200000:raise ValueError("unexpected score length")
    x=np.zeros((n,3,2,128),np.uint8)
    for a,b,p in notes:
        if 0<=p<128 and b>a and b>0:
            a=max(0,a);x[a:b,band(p),0,p]=1;x[a,band(p),1,p]=1
    return x
def dcml(path):
    notes=[]
    for r in read_tsv(path):
        a=num(r.get("quarterbeats"));d=num(r.get("duration_qb"));p=num(r.get("midi"))
        if a is None or d is None or p is None or d<=0 or r.get("gracenote"):continue
        t=round(a*RES);end=max(t+1,round((a+d)*RES));notes.append((t,end,int(p)))
    # DCML tied continuation is not an attack. Retain full sounding spans.
    x=raster_events(notes)
    if x is not None:
        for r in read_tsv(path):
            if str(r.get("tied") or "") not in ("0","-1"):continue
            a=num(r.get("quarterbeats"));p=num(r.get("midi"))
            if a is not None and p is not None and 0<=p<128 and 0<=round(a*RES)<len(x):
                x[round(a*RES),band(int(p)),1,int(p)]=0
    return x
def symphony(root,name):
    notes=[]
    for p in sorted((root/name/"annotations/note").glob("*.csv")):
        if PERC.search(p.stem):continue
        for r in read(p):
            a=round(float(r["onset"])*RES);b=round(float(r["offset"])*RES);pitch=int(float(r["midi_number"]))
            notes.append((a,max(a+1,b),pitch))
    return raster_events(notes)
def blocks(x,source,stage,work):
    out=[]
    # Exact intact real excerpt plus surrounding context for shifted negatives.
    for a in range(16,len(x)-WINDOW-16+1,WINDOW//2):
        v=x[a-16:a+WINDOW+16]
        if len(v)!=WINDOW+32:continue
        core=v[16:16+WINDOW]
        if np.mean(core[:,0,0].any(-1))<.15 or np.mean(core[:,1:,0].any((1,2)))<.25:continue
        out.append((stage,source,work,v.copy()))
    return out
def corpus(root):
    sources=json.loads((ROOT/"research/history/sources.json").read_text())["sources"]
    sources+=[dict(stage=st,name=n,revision=rev,url="https://github.com/DCMLab/"+n) for st,n,rev in NEW]
    train=[];valid=[];reports=[]
    def add(source,stage,items,skipped):
        groups=sorted({work_group(source,n) for n,_ in items},key=lambda n:hashlib.sha256((source+n).encode()).hexdigest())
        if len(groups)<2:raise ValueError("not enough pieces "+source)
        held=set(groups[::5]);a=[];b=[]
        for n,x in items:
            (b if work_group(source,n) in held else a).extend(blocks(x,source,stage,n))
        if not a or not b:raise ValueError("empty split "+source)
        train.extend(a);valid.extend(b)
        row=dict(source=source,stage=STAGE[stage],train_windows=len(a),validation_windows=len(b),held=sorted(held),skipped=skipped)
        reports.append(row);print("CORPUS",json.dumps(row),flush=True)
    for src in sources:
        folder=get_source(src,root/"dcml");items=[];skipped=[]
        for p in sorted((folder/"notes").glob("*.notes.tsv")):
            n=p.name.removesuffix(".notes.tsv");x=dcml(p)
            if x is None:skipped.append(n);continue
            # store only complete blocks per piece, so split before model fit
            items.append((n,x))
        add(src["name"],1 if src["stage"]=="late" else 2 if src["stage"]=="impression" else 0,items,skipped)
    sr=s3_checkout(root/"s3")
    for prefix in ("be","tc"):
        items=[];skipped=[]
        for i in range(1,5):
            n=prefix+str(i);x=symphony(sr,n)
            if x is None:skipped.append(n);continue
            items.append((n,x))
        add("beethoven9" if prefix=="be" else "tchaikovsky6",0,items,skipped)
    return train,valid,reports
def pair(v,rng):
    positive=v[16:16+WINDOW].copy()
    negative=positive.copy()
    # Shift only one register group, with real surrounding context; no wrap,
    # no inserted random notes, no extra silence padded at edges.
    r=rng.randrange(3);delta=rng.choice(SHIFTS)
    negative[:,r]=v[16+delta:16+delta+WINDOW,r]
    return positive,negative
def feature(x):
    # x: B,T,3,2,128. All active pitches preserved in absolute and pitch-class
    # features. Summed chroma clipped at 1 (not an inferred chord).
    x=x.float()
    pc=torch.stack([x[...,p::12].amax(-1) for p in range(12)],-1)
    return torch.cat((x.flatten(2),pc.flatten(2)),dim=-1)
class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(3*2*(128+12),96)
        self.style=nn.Embedding(3,96)
        self.conv=nn.Sequential(nn.Conv1d(96,96,5,padding=2),nn.GELU(),nn.Conv1d(96,96,5,padding=2),nn.GELU())
        self.gru=nn.GRU(96,64,2,batch_first=True,bidirectional=True,dropout=.15)
        self.head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x,s):
        h=self.proj(feature(x))+self.style(s)[:,None,:]
        h=h+self.conv(h.transpose(1,2)).transpose(1,2)
        y,_=self.gru(h)
        return self.head(y.mean(1)).squeeze(-1)
def epoch(model,items,rng,opt=None):
    model.train(opt is not None);tot=0.;wins=0;n=0
    with torch.set_grad_enabled(opt is not None):
        for start in range(0,len(items),24):
            g=items[start:start+24];pairs=[pair(q[3],rng) for q in g]
            st=torch.tensor([q[0] for q in g])
            p=torch.tensor(np.stack([a for a,b in pairs]));q=torch.tensor(np.stack([b for a,b in pairs]))
            # Pairwise ranking avoids learning score-source quality labels.
            delta=model(p,st)-model(q,st)
            loss=F.softplus(-delta).mean()
            if opt:opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            tot+=float(loss.detach())*len(g);wins+=float((delta>0).sum())+.5*float((delta==0).sum());n+=len(g)
    if not n:raise ValueError("empty epoch")
    return dict(loss=tot/n,accuracy=wins/n,pairs=n)
def train(tr,va,out):
    torch.manual_seed(20261216);rng=random.Random(20261216);model=Ranker();hist=[]
    for stage in range(3):
        opt=torch.optim.AdamW(model.parameters(),lr=.0007 if stage==0 else .0003,weight_decay=.02)
        best=float("inf");state=None;best_epoch=0
        for e in range(10):
            pool=[]
            for k in range(stage+1):
                g=[q for q in tr if q[0]==k];sources=sorted({q[1] for q in g})
                for source in sources:
                    z=[q for q in g if q[1]==source]
                    pool+=rng.choices(z,k=max(1,(600 if k==stage else 240)//len(sources)))
            rng.shuffle(pool);a=epoch(model,pool,rng,opt)
            v={}
            for k in range(stage+1):
                g=[q for q in va if q[0]==k];rr=random.Random(100+k)
                v[STAGE[k]]=epoch(model,rr.sample(g,min(350,len(g))),rr)
            loss=v[STAGE[stage]]["loss"]+.5*np.mean([z["loss"] for z in v.values()])
            hist.append(dict(stage=STAGE[stage],epoch=e+1,train=a,validation=v,score=float(loss)))
            print("EPOCH",json.dumps(hist[-1]),flush=True)
            if loss<best:best=loss;state=copy.deepcopy(model.state_dict());best_epoch=e+1
            if e+1-best_epoch>=4:break
        model.load_state_dict(state);torch.save(dict(state=state,stage=STAGE[stage],best_epoch=best_epoch),out/(STAGE[stage]+".pt"))
        print("BEST",STAGE[stage],best_epoch,best,flush=True)
    model.eval()
    final={}
    for k in range(3):
        g=[q for q in va if q[0]==k];rr=random.Random(100+k)
        final[STAGE[k]]=epoch(model,rr.sample(g,min(350,len(g))),rr)
    (out/"training.json").write_text(json.dumps(dict(history=hist,final=final),indent=2))
    print("FINAL VALIDATION",json.dumps(final),flush=True)
    return model,final
def from_midi(parts,y=None):
    x=np.zeros((N,3,2,128),np.uint8)
    for inst in parts:
        for n in inst.notes:
            a=max(0,round(n.start/STEP));b=min(N,max(a+1,round(n.end/STEP)))
            if a<N and b>a:x[a:b,band(n.pitch),0,n.pitch]=1;x[a,band(n.pitch),1,n.pitch]=1
    if y is not None:
        for line in y.T:
            a=0
            while a<N:
                b=a+1
                while b<N and line[b]==line[a]:b+=1
                if line[a]:
                    p=int(line[a]-1);x[a:b,band(p),0,p]=1;x[a,band(p),1,p]=1
                a=b
    return x
@torch.inference_mode()
def rank(model,frames,style):
    # Overlapping four-bar score windows; score both the ends and the join.
    x=torch.tensor(np.stack([frames[a:a+WINDOW] for a in (0,32,64)]))
    return float(model(x,torch.full((len(x),),style,dtype=torch.long)).mean())
def same_notes(a,b):
    return sorted((n.pitch,round(n.start/STEP),round(n.end/STEP)) for n in a.notes)==sorted((n.pitch,round(n.start/STEP),round(n.end/STEP)) for n in b.notes)
def baseline_copy(accepted,ident,source,out):
    shutil.copy2(accepted/"audio"/(source+".mp3"),out/"audio"/(ident+".mp3"))
    shutil.copy2(accepted/"midi"/(source+".mid"),out/"midi"/(ident+".mid"))
    return dict(id=ident,genre=ident,audio="audio/"+ident+".mp3",midi="midi/"+ident+".mid",duration=N*STEP)
def self_test():
    x=np.zeros((WINDOW+32,3,2,128),np.uint8);x[::4,0,1,48]=1;x[:,0,0,48]=1;x[::8,2,1,72]=1;x[:,2,0,72]=1
    a,b=pair(x,random.Random(1));assert a.shape==(WINDOW,3,2,128)
    assert np.array_equal(a,x[16:16+WINDOW])
    assert feature(torch.tensor(a[None])).shape==(1,WINDOW,840)
    m=Ranker();loss=m(torch.tensor(a[None]),torch.tensor([0])).mean();loss.backward()
    print("PASS: full-score raster, intact positive, shifted real-score negative, ranker gradient",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--lines",type=Path,required=True);p.add_argument("--historical",type=Path,required=True);p.add_argument("--accepted",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("compatibility-data"));p.add_argument("--out",type=Path,default=Path("retained-audition"))
    a=p.parse_args();torch.set_num_threads(4);self_test()
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    tr,va,report=corpus(a.data);(a.out/"corpus.json").write_text(json.dumps(report,indent=2))
    ranker,validation=train(tr,va,a.out)
    ck=torch.load(a.lines/"lines.pt",map_location="cpu",weights_only=False)
    model=Lines();model.load_state_dict(ck["state"]);model.eval()
    # No training step or parameter change on the accepted generation model.
    before={k:v.clone() for k,v in model.state_dict().items()}
    tracks=[]
    for group in range(1,4):
        # Same source, same historical accompaniment, original accepted
        # 8-bar audio copied byte-for-byte, not re-rendered as reference.
        label,style,source=STYLES[1 if group!=2 else 2]
        baseid=f"group{group:02d}_{label}_joint"
        accepted=pm.PrettyMIDI(str(a.accepted/"midi"/(baseid+".mid")))
        parts,f,attacks=load_base(a.historical/"midi"/f"group{group:02d}_{source}.mid")
        assert len(accepted.instruments)==5
        assert all(same_notes(parts[j],accepted.instruments[j]) for j in range(3)),"accepted accompaniment mismatch"
        old=np.stack([raster(i)[0] for i in accepted.instruments[-2:]],1)
        oldstat=stats(old,f);oldscore=score(oldstat);oldframes=from_midi(accepted.instruments)
        row=baseline_copy(a.accepted,f"group{group:02d}_baseline14",baseid,a.out)
        row.update(model="accepted14",pair=str(group),seed=0,metrics=oldstat);tracks.append(row)
        # Only candidates from the original conditional generation engine.
        # Keep old handcrafted score near the accepted reference; cannot
        # certify music quality, but avoids overriding all previous safeguards.
        pool=[]
        for j in range(24):
            seed=20261216+group*1000+style*100+j*137
            try:y=generate(model,f,attacks,style,seed,True)
            except ValueError:continue
            s=stats(y,f)
            if s["counter_notes"]<5 or s["joint_coverage"]<.25 or s["non_octave_fraction"]<.45 or s["lead_notes"]<8 or s["lead_pitch_change_fraction"]<.10:continue
            q=score(s)
            if q<oldscore-.08:continue
            if s["strong_clash_fraction"]>oldstat["strong_clash_fraction"]+.03:continue
            if np.array_equal(old,y):continue
            pool.append((seed,y,s,q,from_midi(parts[:3],y)))
        print("CANDIDATES",group,len(pool),flush=True)
        for k in (1,2):
            stage=STAGE[k];ident=f"group{group:02d}_{stage}"
            base_rank=rank(ranker,oldframes,k)
            chosen=None;best=base_rank+.03
            # Validation is a synthetic corruption task, not music quality.
            # If the adapter cannot even solve that task, never use it.
            if validation[stage]["accuracy"]>=.60 and validation["foundation"]["accuracy"]>=.60:
                for seed,y,s,q,x in pool:
                    r=rank(ranker,x,k)
                    if r>best:best=r;chosen=(seed,y,s,q)
            if chosen is None:
                row=baseline_copy(a.accepted,ident,baseid,a.out);s=oldstat;seed=0;q=oldscore;best=base_rank
            else:
                seed,y,s,q=chosen
                row=render(parts,y,"joint",ident,a.out)
            row.update(model=stage,pair=str(group),seed=seed,metrics=s,retained_original=chosen is None,
                       learned_score=best,baseline_learned_score=base_rank,original_score=q,baseline_original_score=oldscore)
            tracks.append(row)
            print("VALID",ident,json.dumps(dict(retained_original=chosen is None,rank_gain=best-base_rank,original_score=q,baseline_score=oldscore,eligible=len(pool))),flush=True)
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items()),"accepted model changed"
    assert len(tracks)==9
    payload=dict(version=1,batch="retained-score-18",tracks=tracks,research_only=True,validation=validation)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research only. DCML CC BY-NC-SA 4.0; S3 repository MIT, source rights require verification. No source score excerpts exported. See COMPOSER-TRIAL-18.md.\n")
    print("PASS: frozen accepted model and nine matched listening tracks",flush=True)
if __name__=="__main__":main()
