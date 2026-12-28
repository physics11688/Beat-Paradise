#!/usr/bin/env python3
"""Trial 13: orchestral melody/counterline research, not a complete composer.
S3 annotated Beethoven 9 / Tchaikovsky 6; Hauptstimme Beethoven 5–8.
Quantized highest pitch per part, not full polyphonic orchestration.
"""
import argparse, collections, copy, csv, io, json, math, random, re, subprocess, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
RES=4
S3="f845a46314fc603259bbe9bdf773a7bb2d235295"
HAUPT="9309b15c44b8e1e8c5ebce5b88173a16f72dd243"
CLASSES=129
PERC=re.compile(r"timp|drum|cymbal|triangle|tam.?tam|percussion",re.I)
def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def tick(v):return int(round(float(v)*RES))
def pitched(v):
    m=re.fullmatch(r"([A-Ga-g])([#b-]*)(-?\d+)",str(v).strip())
    if not m:return 0
    n=12*(int(m[3])+1)+dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[m[1].upper()]+m[2].count("#")-m[2].count("-")-m[2].count("b")
    return n+1 if 0<=n<128 else 0
def download(root,path):
    dst=root/path
    if not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True)
        url="https://raw.githubusercontent.com/MarkGotham/Hauptstimme/"+HAUPT+"/"+urllib.parse.quote(path,safe="/")
        with urllib.request.urlopen(url,timeout=90) as f: data=f.read()
        dst.write_bytes(data)
    return dst
def s3_checkout(root):
    if not root.exists():
        root.mkdir(parents=True)
        subprocess.run(["git","init","-q",str(root)],check=True)
        subprocess.run(["git","-C",str(root),"fetch","--depth=1","--filter=blob:none","https://github.com/iis-mctl/mctl-symphony-dataset.git",S3],check=True)
        subprocess.run(["git","-C",str(root),"sparse-checkout","init","--cone"],check=True)
        subprocess.run(["git","-C",str(root),"sparse-checkout","set"]+[f"symbolic_symphony_set/{m}/annotations" for m in [f"{p}{i}" for p in ("be","tc") for i in range(1,5)]],check=True)
        subprocess.run(["git","-C",str(root),"checkout","-q","--detach","FETCH_HEAD"],check=True)
    assert subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()==S3
    return root/"symbolic_symphony_set"
def fill_role(dest,start,end,val):
    a=max(0,tick(start));b=min(len(dest),tick(end))
    if b>a:dest[a:b]=val
def form_features(n,rows,starts,ends):
    f=np.zeros((n,2),np.float32)
    for r in rows:
        a=max(0,tick(r[starts]));b=min(n,tick(r[ends]))
        if b>a:
            f[a:b,0]=np.arange(b-a)/max(1,b-a-1)
            f[a:b,1]=min(1,(b-a)/(RES*64))
    return f
def s3_data(root,name):
    path=root/name/"annotations"
    files=sorted(p for p in (path/"note").glob("*.csv") if not PERC.search(p.stem))
    notes=[read(p) for p in files]
    if not notes:raise ValueError("missing S3 notes "+name)
    n=max(tick(r["offset"]) for rows in notes for r in rows)+1
    x=np.zeros((n,len(files)),np.int16);mel=np.zeros_like(x,dtype=bool)
    for j,(p,rows) in enumerate(zip(files,notes)):
        for r in rows:
            a=max(0,tick(r["onset"]));b=min(n,max(a+1,tick(r["offset"])))
            midi=int(float(r["midi_number"]))
            if 0<=midi<128 and b>a:x[a:b,j]=np.maximum(x[a:b,j],midi+1)
        roles=path/"orchestral_texture"/p.name
        if roles.exists():
            for r in read(roles):
                if "mel" in r["role"].lower():fill_role(mel[:,j],r["onset"],r["offset"],True)
    beats=sorted({max(0,tick(r["onset"])) for r in read(path/"temporal_attributes/downbeat.csv") if tick(r["onset"])<n})
    form=read(path/"form/form_analysis.csv")
    ff=form_features(n,form,"phrase onset","phrase offset")
    # Full movement, preserve exact annotations and labels for reporting.
    meta=dict(phrases=len(form),themes=sorted({r["theme"] for r in form}),sections=sorted({r["section"] for r in form}),
              meters=read(path/"temporal_attributes/time_signature.csv"),
              cadence_count=len(read(path/"form/cadence.csv")),harmony_count=len(read(path/"form/harmony.csv")))
    return x,mel,beats,ff,meta
def haupt_data(root,symphony,movement,opus):
    base=f"data/Beethoven,_Ludwig_van/Symphony_No.{symphony},_Op.{opus}/{movement}/Beethoven_Op.{opus}_{movement}"
    score=read(download(root,base+".csv"));rels=read(download(root,base+"_part_relations.csv"))
    cols=[k for k in score[0] if k not in ("qstamp","tstamp","measure","beat") and not PERC.search(k)]
    times=np.array([max(0,tick(r["qstamp"])) for r in score])
    if np.any(np.diff(times)<0):raise ValueError("unordered score "+base)
    n=int(times[-1])+1
    pos=np.searchsorted(times,np.arange(n),side="right")-1
    vals=np.array([[pitched(r[k]) for k in cols] for r in score],np.int16)
    x=vals[np.maximum(pos,0)];x[pos<0]=0
    mel=np.zeros_like(x,dtype=bool)
    for r in rels:
        for j,k in enumerate(cols):
            if "main part" in r.get(k,"").lower():fill_role(mel[:,j],r["qstamp_start"],r["qstamp_end"],True)
    beats=[];last=None
    for r,t in zip(score,times):
        if r["measure"]!=last:
            beats.append(int(t));last=r["measure"]
    beats=sorted(set(beats))
    ff=form_features(n,rels,"qstamp_start","qstamp_end")
    return x,mel,beats,ff,dict(annotation_blocks=len(rels))
def changes(v):
    return np.r_[True,v[1:]!=v[:-1]]
def candidate(x,mel):
    """One representative annotated melodic part; independent second-line proxy.
    Do not label heuristic selections as verified obbligato."""
    active=x>0
    role=(active&mel).sum(0)
    if not role.max():return None
    main=int(np.argmax(role));lead=x[:,main]
    best=None
    for j in range(x.shape[1]):
        if j==main:continue
        v=x[:,j];both=(v>0)&(lead>0)
        if both.sum()<max(8,len(v)*.22):continue
        independent=float(np.mean((v[both]-lead[both])%12!=0))
        moving=int((changes(v)&(v>0)).sum())
        if independent<.40 or moving<3:continue
        aa=changes(lead)&both;bb=changes(v)&both
        nonsync=float((aa^bb).sum()/max(1,(aa|bb).sum()))
        # Favor independently moving and annotated melody, not sheer density.
        melody=float((mel[:,j]&active[:,j]).sum()/max(1,active[:,j].sum()))
        score=independent+.60*nonsync+.8*melody+.25*float(both.mean())-.12*abs(moving/max(1,(changes(lead)&(lead>0)).sum())-1)
        if best is None or score>best[0]:best=(score,j,independent,nonsync,melody)
    if best is None:return None
    _,j,ind,ns,annot=best
    # Accompaniment input excludes the selected pair and their near-octave doubles.
    keep=[]
    for k in range(x.shape[1]):
        if k in (main,j):continue
        q=x[:,k];duplicated=False
        for p in (lead,x[:,j]):
            b=(q>0)&(p>0)
            if b.sum()>=max(8,len(q)*.20) and np.mean((q[b]-p[b])%12==0)>.90:
                duplicated=True
        if not duplicated:keep.append(k)
    chroma=np.zeros((len(x),12),np.float32)
    for k in keep:
        p=x[:,k];ids=np.flatnonzero(p>0)
        chroma[ids,(p[ids]-1)%12]=1
    return lead,x[:,j],chroma,dict(independence=ind,asynchrony=ns,secondary_melody_annotation=annot)
def examples(x,mel,beats,ff,style,work):
    # Contiguous validation region inside each movement, with 4-bar guards.
    # Not independent-work evaluation: explicitly report that limitation.
    tr=[];va=[];stats=[];nbar=len(beats)-1
    lo=int(nbar*.65);hi=int(nbar*.85)
    for i in range(0,nbar-3,4):
        a,b=beats[i],beats[i+4]
        if b-a<16 or b-a>RES*32:continue
        is_val=i>=lo and i+4<=hi
        is_train=i+4<=lo-4 or i>=hi+4
        if not(is_val or is_train):continue
        found=candidate(x[a:b],mel[a:b])
        if found is None:continue
        lead,other,chroma,stat=found
        # Meter/actual bar positions preserved, including 5/4 and meter changes.
        pos=np.zeros((b-a,4),np.float32)
        for k in range(i,i+4):
            left,right=beats[k]-a,beats[k+1]-a
            if right<=left:continue
            q=np.arange(right-left)
            pos[left:right,0]=q/max(1,right-left)
            pos[left:right,1]=(q%RES)/RES
            pos[left:right,2]=(right-left)/(RES*8)
            pos[left:right,3]=(k-i)/3
        ctx=np.concatenate([chroma,pos,ff[a:b]],1)
        item=(style,torch.tensor(np.stack([lead,other],1),dtype=torch.long),torch.tensor(ctx),work)
        (va if is_val else tr).append(item)
        stats.append(stat)
    return tr,va,dict(train=len(tr),validation=len(va),
            mean_independence=float(np.mean([s["independence"] for s in stats])) if stats else 0,
            mean_asynchrony=float(np.mean([s["asynchrony"] for s in stats])) if stats else 0,
            annotated_secondary_fraction=float(np.mean([s["secondary_melody_annotation"] for s in stats])) if stats else 0)
class Lines(nn.Module):
    def __init__(self):
        super().__init__()
        self.pitch=nn.Embedding(CLASSES,24)
        self.style=nn.Embedding(3,12)
        self.gru=nn.GRU(48+12+18,112,2,batch_first=True,dropout=.18)
        self.lead=nn.Linear(112,CLASSES)
        self.counter=nn.Sequential(nn.Linear(136,112),nn.GELU(),nn.Linear(112,CLASSES))
    def forward(self,prev,ctx,sty,lead,hidden=None):
        z=torch.cat([self.pitch(prev[:,:,0]),self.pitch(prev[:,:,1]),self.style(sty)[:,None,:].expand(-1,prev.shape[1],-1),ctx],-1)
        h,hidden=self.gru(z,hidden)
        return self.lead(h),self.counter(torch.cat([h,self.pitch(lead)],-1)),hidden
def batches(items,rng,train):
    ids=list(range(len(items)))
    if train:rng.shuffle(ids)
    for start in range(0,len(ids),16):
        group=[items[i] for i in ids[start:start+16]]
        n=max(len(y) for _,y,_,_ in group)
        y=torch.zeros((len(group),n,2),dtype=torch.long);ctx=torch.zeros((len(group),n,18));mask=torch.zeros((len(group),n),dtype=torch.bool)
        for i,(_,p,f,_) in enumerate(group):
            y[i,:len(p)]=p;ctx[i,:len(p)]=f;mask[i,:len(p)]=True
        prev=torch.cat([torch.zeros_like(y[:,:1]),y[:,:-1]],1)
        yield prev,y,ctx,mask,torch.tensor([s for s,_,_,_ in group])
def epoch(model,items,rng,opt=None):
    model.train(opt is not None);tot=np.zeros(2);count=0;correct=np.zeros(2);changed=np.zeros(2);change_ok=np.zeros(2);hold=np.zeros(2)
    with torch.set_grad_enabled(opt is not None):
        for prev,y,ctx,m,sty in batches(items,rng,opt is not None):
            l,c,_=model(prev,ctx,sty,y[:,:,0]);n=int(m.sum());loss=0
            for k,p in enumerate((l,c)):
                ce=F.cross_entropy(p.transpose(1,2),y[:,:,k],reduction="none")
                ch=(prev[:,:,k]!=y[:,:,k])&m
                loss+=(ce*m*(1+2*ch)).sum()/max(1,n*2)
                tot[k]+=float((ce*m).sum().detach());guess=p.argmax(-1)
                correct[k]+=int(((guess==y[:,:,k])&m).sum());changed[k]+=int(ch.sum())
                change_ok[k]+=int(((guess==y[:,:,k])&ch).sum());hold[k]+=int(((prev[:,:,k]==y[:,:,k])&m).sum())
            if opt is not None:
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            count+=n
    return dict(ticks=count,nll=(tot/max(1,count)).tolist(),accuracy=(correct/max(1,count)).tolist(),
                hold_baseline=(hold/max(1,count)).tolist(),change_accuracy=(change_ok/np.maximum(1,changed)).tolist())
def self_test():
    assert pitched("B-5")==83 and pitched("C4")==61 and pitched("r")==0
    a=np.array([61,63,65,66]*8);b=np.array([68,68,69,70,71,71,70,69]*4)
    x=np.stack([a,a+12,b],1);m=np.ones_like(x,dtype=bool);m[:,1]=False
    res=candidate(x,m);assert res is not None and np.array_equal(res[1],b)
    model=Lines();y=torch.tensor(np.stack([a,b],1));f=torch.tensor(np.zeros((len(a),18),np.float32))
    opt=torch.optim.AdamW(model.parameters(),lr=.001);r=epoch(model,[(0,y,f,"test")],random.Random(0),opt)
    assert r["ticks"]==32 and all(math.isfinite(v) for v in r["nll"])
    print("PASS: pitch parsing, octave-double rejection, conditional two-line gradient",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=Path("symphony-research"));ap.add_argument("--data",type=Path,default=Path("symphony-data"));a=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(20261216);rng=random.Random(20261216);self_test()
    root=s3_checkout(a.data/"s3");train=[];valid=[];reports=[]
    for sym,opus,nmov in ((5,67,4),(6,68,5),(7,92,4),(8,93,4)):
        for mov in range(1,nmov+1):
            work=f"beethoven{sym}-{mov}"
            x,m,b,f,meta=haupt_data(a.data/"haupt",sym,mov,opus)
            tr,va,stat=examples(x,m,b,f,0,work)
            train+=tr;valid+=va
            row=dict(work=work,source="Hauptstimme",bars=len(b)-1,**meta,**stat);reports.append(row);print("MOVEMENT",json.dumps(row),flush=True)
    for prefix,style in (("be",1),("tc",2)):
        for mov in range(1,5):
            work=prefix+str(mov);x,m,b,f,meta=s3_data(root,work)
            tr,va,stat=examples(x,m,b,f,style,work);train+=tr;valid+=va
            row=dict(work=work,source="S3",bars=len(b)-1,**meta,**stat);reports.append(row);print("MOVEMENT",json.dumps(row),flush=True)
    if any(not any(q[0]==s for q in train) or not any(q[0]==s for q in valid) for s in range(3)):
        raise ValueError("missing training or validation style")
    a.out.mkdir(parents=True,exist_ok=False)
    model=Lines();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    hist=[];best=float("inf");best_state=None;best_epoch=0
    # Priority: balance three groups, and explicitly oversample Ninth finale.
    groups=[[q for q in train if q[0]==s] for s in range(3)]
    prior={str(s):epoch(model,[q for q in valid if q[0]==s],rng) for s in range(3)}
    for e in range(24):
        pool=[]
        for s,g in enumerate(groups):
            weights=[2.5 if q[3]=="be4" else 1.0 for q in g]
            pool+=rng.choices(g,weights,k=min(600,max(len(g),200)))
        r=epoch(model,pool,rng,opt)
        v={str(s):epoch(model,[q for q in valid if q[0]==s],rng) for s in range(3)}
        score=float(np.mean([np.mean(z["nll"]) for z in v.values()]))
        hist.append(dict(epoch=e+1,train=r,validation=v,score=score))
        print("EPOCH",e+1,json.dumps(dict(validation=v,score=score)),flush=True)
        if score<best:
            best=score;best_state=copy.deepcopy(model.state_dict());best_epoch=e+1
        if e+1-best_epoch>=5:break
    model.load_state_dict(best_state)
    torch.save(dict(state=best_state,res=RES,styles=["beethoven5-8","beethoven9","tchaikovsky6"],best_epoch=best_epoch),a.out/"lines.pt")
    report=dict(sources={"S3":S3,"Hauptstimme":HAUPT},movements=reports,initial_validation=prior,
                history=hist,best_epoch=best_epoch,best_score=best,
                note="Second-line proxy; contiguous held-out blocks within movements, not independent works; highest pitch per part; no verified obbligato labels.")
    (a.out/"analysis.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research only. S3 repository MIT license; verify score and annotation rights before release. Hauptstimme scores CC0, annotations CC BY-SA, code MIT. See research/symphony/README.md. No source scores redistributed.\n")
    print("PASS: symphonic conditional melody/counterline training",best_epoch,best,flush=True)
if __name__=="__main__":main()
