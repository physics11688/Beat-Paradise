#!/usr/bin/env python3
"""Trial 19: continue training the accepted conditional two-line generator.
Keep the original harmony/form/decoder and original checkpoint unchanged.
Research only. New piano melody/inner-line extraction is an explicit proxy.
"""
import argparse, copy, hashlib, json, math, random, re, shutil, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research/history"))
from curriculum import read_tsv,num,get_source,work_group,tonic_pc
sys.path.insert(0,str(ROOT/"research/symphony"))
from lines import Lines,RES,CLASSES,changes,s3_checkout,s3_data,haupt_data,examples,batches,epoch
from audition import load_base,generate,stats,score,render,STEP,N
NEW=[
 ("late","liszt_pelerinage","f1cfd308adba5763aad3a18885eac48d42449fc4"),
 ("late","wagner_overtures","fe316b6ce8ba1e5f5ee01a01b323f3d13a876382"),
 ("impression","debussy_suite_bergamasque","322ece590e536924308a551a69d9c1520248d3d5"),
 ("impression","ravel_piano","5a97ccee5383a87dc38688733a59dba499ef44d9")]
STYLES=["beethoven5-8","beethoven9","tchaikovsky6"]+[n for _,n,_ in NEW]
def old_corpus(root):
    tr=[];va=[]
    def collect(x,m,b,f,s,n):
        a,z,report=examples(x,m,b,f,s,n);tr.extend(a);va.extend(z)
        print("REPLAY",n,len(a),len(z),flush=True)
    for sym,opus,count in ((5,67,4),(6,68,5),(7,92,4),(8,93,4)):
        for mov in range(1,count+1):
            x,m,b,f,_=haupt_data(root/"haupt",sym,mov,opus)
            collect(x,m,b,f,0,f"beethoven{sym}-{mov}")
    sr=s3_checkout(root/"s3")
    for prefix,s in (("be",1),("tc",2)):
        for mov in range(1,5):
            name=prefix+str(mov);x,m,b,f,_=s3_data(sr,name)
            collect(x,m,b,f,s,name)
    return tr,va
def piano_piece(path,hpath,style,work):
    notes=read_tsv(path);hs=read_tsv(hpath)
    keys=[tonic_pc(str(r.get("globalkey") or "")) for r in hs]
    key=next((k for k in keys if k is not None),None)
    if key is None:return []
    # Transpose entire score together toward C; not individual pitches.
    shift=(-key+6)%12-6
    raw=[];bars={}
    for r in notes:
        t=num(r.get("quarterbeats"));d=num(r.get("duration_qb"));p=num(r.get("midi"));on=num(r.get("mc_onset"))
        if t is None or d is None or p is None or d<=0 or r.get("gracenote"):continue
        a=round(t*RES);b=max(a+1,round((t+d)*RES));pitch=int(p)+shift
        if not 0<=pitch<128:continue
        try:part=(int(r["staff"]),int(r["voice"]))
        except (KeyError,ValueError):continue
        raw.append((a,b,pitch,part))
        if on is not None:
            start=round((t-4*on)*RES);bars[start]=r.get("timesig","")
    if not raw:return []
    n=max(b for a,b,p,k in raw)
    if n>100000:return []
    parts=sorted({k for a,b,p,k in raw});idx={p:i for i,p in enumerate(parts)}
    roll=np.zeros((n,len(parts),128),np.bool_)
    for a,b,p,k in raw:
        if b>0:roll[max(0,a):b,idx[k],p]=1
    # Use annotated measure starts; require complete four-bar windows.
    beats=sorted({max(0,a) for a in bars if 0<=a<n})
    result=[]
    for i in range(0,len(beats)-4,4):
        a,b=beats[i],beats[i+4]
        if b-a<24 or b-a>128:continue
        z=roll[a:b]
        # Highest and lowest sounding note per notated voice. These are
        # melodic proxies, not verified melody/obbligato annotations.
        v=[]
        for j in range(len(parts)):
            xx=z[:,j];active=xx.any(-1)
            for top in (True,False):
                p=(128-np.argmax(xx[:,::-1],axis=1)) if top else (np.argmax(xx,axis=1)+1)
                p=np.where(active,p,0).astype(np.int16)
                if (p>0).mean()>=.35 and (changes(p)&(p>0)).sum()>=4:
                    if not any(j==k and np.array_equal(p,q) for k,q in v):v.append((j,p))
        if len(v)<2:continue
        # Favor upper melodic line with an independently moving mid-register
        # second line. Both selected from the SAME score, same time.
        leadj,lead=max(v,key=lambda jp:np.median(jp[1][jp[1]>0])+5*(jp[1]>0).mean())
        choices=[]
        for j,p in v:
            both=(lead>0)&(p>0)
            if both.mean()<.25:continue
            independent=float(np.mean((lead[both]-p[both])%12!=0))
            if independent<.45:continue
            ca=changes(lead)&both;cb=changes(p)&both
            async_=float((ca^cb).sum()/max(1,(ca|cb).sum()))
            reg=float(np.median(p[p>0]))
            if reg<45 or reg>87:continue
            q=independent+.6*async_+.25*both.mean()-.025*abs(reg-65)
            choices.append((q,j,p))
        if not choices:continue
        _,otherj,other=max(choices,key=lambda q:q[0])
        # Preserve all remaining sounding pitches, even in a selected voice
        # which plays a chord; exclude only the two selected notes.
        remain=z.copy()
        for j,p in ((leadj,lead),(otherj,other)):
            t=np.flatnonzero(p>0);remain[t,j,p[t]-1]=False
        active=remain.any(1);chroma=np.stack([active[:,k::12].any(1) for k in range(12)],1).astype(np.float32)
        if np.mean(chroma.any(1))<.30:continue
        pos=np.zeros((b-a,6),np.float32)
        for k in range(i,i+4):
            l,r=beats[k]-a,beats[k+1]-a;t=np.arange(r-l)
            pos[l:r,0]=t/max(1,r-l);pos[l:r,1]=(t%RES)/RES
            pos[l:r,2]=(r-l)/(RES*8);pos[l:r,3]=(k-i)/3
        # Same explicit four-bar phrase proxy as Trial 14 inference.
        pos[:,4]=np.linspace(0,1,b-a);pos[:,5]=min(1,(b-a)/(RES*64))
        f=np.concatenate([chroma,pos],1)
        result.append((style,torch.tensor(np.stack([lead,other],1),dtype=torch.long),torch.tensor(f),work))
    return result
def new_corpus(root):
    tr=[];va=[];reports=[]
    for sid,(stage,name,rev) in enumerate(NEW,3):
        src=dict(name=name,revision=rev,url="https://github.com/DCMLab/"+name)
        folder=get_source(src,root);pieces=[]
        for h in sorted((folder/"harmonies").glob("*.harmonies.tsv")):
            work=h.name.removesuffix(".harmonies.tsv");p=folder/"notes"/(work+".notes.tsv")
            if p.exists():
                z=piano_piece(p,h,sid,work)
                if z:pieces.append((work,z))
        groups=sorted({work_group(name,w) for w,_ in pieces},key=lambda k:hashlib.sha256((name+k).encode()).hexdigest())
        if len(groups)<2:raise ValueError("insufficient independent pieces "+name)
        held=set(groups[::5])
        a=[q for w,z in pieces if work_group(name,w) not in held for q in z]
        b=[q for w,z in pieces if work_group(name,w) in held for q in z]
        if not a or not b:raise ValueError("empty new style "+name)
        tr+=a;va+=b
        row=dict(style=name,stage=stage,train=len(a),validation=len(b),held=sorted(held),pieces=len(pieces));reports.append(row)
        print("CORPUS",json.dumps(row),flush=True)
    return tr,va,reports
def expanded(old):
    model=copy.deepcopy(old)
    e=nn.Embedding(7,12)
    with torch.no_grad():
        e.weight[:3].copy_(old.style.weight)
        for i in range(3,7):e.weight[i].copy_(old.style.weight[1 if i<5 else 2])
    model.style=e
    return model
def fit_epoch(model,teacher,items,rng,opt):
    model.train();teacher.eval();total=0.;ticks=0
    for prev,y,ctx,m,sty in batches(items,rng,True):
        l,c,_=model(prev,ctx,sty,y[:,:,0]);count=int(m.sum());loss=0
        for k,p in enumerate((l,c)):
            ce=F.cross_entropy(p.transpose(1,2),y[:,:,k],reduction="none")
            ch=(prev[:,:,k]!=y[:,:,k])&m
            loss+=(ce*m*(1+2*ch)).sum()/max(1,2*count)
        old=sty<3
        if old.any():
            with torch.no_grad():tl,tc,_=teacher(prev[old],ctx[old],sty[old],y[old,:,0])
            for p,q in ((l[old],tl),(c[old],tc)):
                kl=F.kl_div(p.log_softmax(-1),q.softmax(-1),reduction="none").sum(-1)
                loss+=.6*(kl*m[old]).sum()/max(1,int(m[old].sum()))
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        ticks+=count;total+=float(loss.detach())*count
    return total/max(1,ticks)
def evaluate(model,items,rng,ids):
    return {STYLES[s]:epoch(model,[q for q in items if q[0]==s],rng) for s in ids}
def avg_nll(v):return float(np.mean(v["nll"]))
def train(model,teacher,tr,va,out):
    rng=random.Random(20261216);torch.manual_seed(20261216)
    original=evaluate(teacher,va,rng,range(3));history=[]
    print("ORIGINAL",json.dumps(original),flush=True)
    for stage,newids in (("late",(3,4)),("impression",(5,6))):
        ids=range(max(newids)+1)
        prior=evaluate(model,va,rng,ids)
        opt=torch.optim.AdamW(model.parameters(),lr=.00018,weight_decay=.005)
        best=float("inf");state=None;be=0
        for e in range(16):
            pool=[]
            for s in ids:
                g=[q for q in tr if q[0]==s]
                pool+=rng.choices(g,k=240 if s in newids else 140)
            loss=fit_epoch(model,teacher,pool,rng,opt)
            val=evaluate(model,va,rng,ids)
            newloss=np.mean([avg_nll(val[STYLES[s]]) for s in newids])
            oldreg=np.mean([max(0,avg_nll(val[k])-avg_nll(original[k])) for k in original])
            priorreg=np.mean([max(0,avg_nll(val[STYLES[s]])-avg_nll(prior[STYLES[s]])) for s in ids if s not in newids])
            metric=float(newloss+2*oldreg+priorreg)
            row=dict(stage=stage,epoch=e+1,train_loss=loss,validation=val,score=metric)
            history.append(row);print("EPOCH",json.dumps(row),flush=True)
            if metric<best:best=metric;state=copy.deepcopy(model.state_dict());be=e+1
            if e+1-be>=5:break
        model.load_state_dict(state)
        torch.save(dict(state=state,styles=STYLES,res=RES,best_epoch=be,initialized_from="Trial13 lines.pt",stage=stage),out/(stage+".pt"))
        print("BEST",stage,be,best,flush=True)
    final=evaluate(model,va,rng,range(7))
    print("FINAL",json.dumps(final),flush=True)
    (out/"training.json").write_text(json.dumps(dict(original=original,final=final,history=history),indent=2))
    return model.eval()
def self_test(old,model):
    old.eval();model.eval()
    p=torch.zeros((1,8,2),dtype=torch.long);c=torch.zeros((1,8,18));s=torch.tensor([1]);l=p[:,:,0]
    with torch.no_grad():
        a,b,_=old(p,c,s,l);x,y,_=model(p,c,s,l)
    assert torch.equal(a,x) and torch.equal(b,y),"initial expansion changed old output"
    print("PASS: inherited weights preserve exact old logits",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--lines",type=Path,required=True);p.add_argument("--historical",type=Path,required=True);p.add_argument("--accepted",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("continued-data"));p.add_argument("--out",type=Path,default=Path("continued-audition"))
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("audio","midi"):(a.out/d).mkdir()
    ck=torch.load(a.lines/"lines.pt",map_location="cpu",weights_only=False)
    old=Lines();old.load_state_dict(ck["state"]);old.eval();before={k:v.clone() for k,v in old.state_dict().items()}
    model=expanded(old);self_test(old,model)
    tr,va=old_corpus(a.data/"replay");t,v,reports=new_corpus(a.data/"new")
    (a.out/"corpus.json").write_text(json.dumps(reports,indent=2))
    model=train(model,old,tr+t,va+v,a.out)
    assert any(not torch.equal(model.state_dict()[k],before[k]) for k in before if k!="style.weight"),"no generator weight update"
    original_catalog=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[]
    for g,style,source in ((1,1,"beethoven"),(2,2,"tchaikovsky"),(3,1,"beethoven")):
        orig=f"group{g:02d}_{STYLES[style]}_joint";original=next(r for r in original_catalog if r["id"]==orig)
        seed=int(original["seed"])
        ident=f"group{g:02d}_accepted14"
        for folder,suffix in (("audio",".mp3"),("midi",".mid")):
            shutil.copy2(a.accepted/folder/(orig+suffix),a.out/folder/(ident+suffix))
        row=dict(original,id=ident,model="accepted14",pair=str(g),audio="audio/"+ident+".mp3",midi="midi/"+ident+".mid")
        tracks.append(row)
        parts,f,attacks=load_base(a.historical/"midi"/f"group{g:02d}_{source}.mid")
        # Use the accepted seed for each variant. No candidate rejection,
        # ranking or post-hoc harmony change. Same source/tempo/render.
        for sid in (style,3,4,5,6):
            name="continued_oldstyle" if sid==style else STYLES[sid]
            ident=f"group{g:02d}_{name}"
            y=generate(model,f,attacks,sid,seed,True)
            s=stats(y,f);row=render(parts,y,"joint",ident,a.out)
            row.update(model=name,pair=str(g),seed=seed,metrics=s,original_decoder_score=score(s))
            tracks.append(row);print("VALID",ident,json.dumps(s),flush=True)
    assert all(torch.equal(v,before[k]) for k,v in old.state_dict().items()),"original changed"
    assert len(tracks)==18
    payload=dict(version=1,batch="continued-score-19",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research only. DCML CC BY-NC-SA 4.0, S3 MIT repository with source rights requiring verification, Hauptstimme CC BY-SA annotations. See COMPOSER-TRIAL-19.md.\n")
    print("PASS: inherited generator continued training, 18 unfiltered comparison tracks",flush=True)
if __name__=="__main__":main()
