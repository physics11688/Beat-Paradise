#!/usr/bin/env python3
"""Historical curriculum: train a separate high-level musical grammar model.
Research-only NC corpus. Does not modify the Trial 10 note decoder.
"""
import argparse, collections, copy, csv, hashlib, json, math, random, re, subprocess
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
STAGES=("baroque","classical","beethoven","romantic","tchaikovsky")
FIELDS=("chord","localkey","mode","duration","meter","beat_position","cadence","phrase_marker","note_density","lead_pc","lead_register","bass_pc","span")
EPOCHS=(5,6,12,6,12)
MANIFEST=Path(__file__).resolve().with_name("sources.json")
def read_tsv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))
def num(s):
    try:return float(Fraction(str(s)))
    except (ValueError,ZeroDivisionError,TypeError):return None
def field(r,k,default="none"):
    return str(r.get(k) or default).strip() or default
def tonic_pc(k):
    m=re.fullmatch(r"([a-gA-G])([#b-]*)",k)
    if not m:return None
    return (dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[m[1].upper()]+m[2].count("#")-m[2].count("b")-m[2].count("-"))%12
def extract(hpath,npath):
    labels=read_tsv(hpath);notes=read_tsv(npath)
    events=[]
    for r in notes:
        t=num(r.get("quarterbeats"));p=num(r.get("midi"))
        if t is not None and p is not None and not r.get("gracenote"):
            events.append((t,int(p)))
    events.sort()
    times=np.array([q[0] for q in events]);pitches=np.array([q[1] for q in events])
    out=[]
    for r in labels:
        t=num(r.get("quarterbeats"));d=num(r.get("duration_qb"))
        if t is None or d is None or d<0:continue
        chord=field(r,"chord")
        cadence=field(r,"cadence");phrase=field(r,"phraseend")
        if chord=="none" and cadence=="none" and phrase=="none":continue
        a,b=np.searchsorted(times,[t,t+max(d,1e-8)])
        ps=pitches[a:b]
        pc=tonic_pc(field(r,"globalkey"))
        # Notehead descriptors (not voice assignments; ties included).
        # No claim that max pitch is always the melodic voice.
        if len(ps) and pc is not None:
            lead=str((int(ps.max())-pc)%12);bass=str((int(ps.min())-pc)%12)
            register=str(int(ps.max())//12);span=str(min(7,int(ps.max()-ps.min())//6))
        else:lead=bass=register=span="none"
        den=str(min(16,int(round(len(ps)/max(.25,d)))))
        dur=str(Fraction(d).limit_denominator(96)) if d<=16 else "16+"
        out.append((chord,field(r,"localkey"),field(r,"globalkey_is_minor"),
                    dur,field(r,"timesig"),field(r,"mc_onset"),
                    cadence,phrase,den,lead,register,bass,span))
    return out
def work_group(source,name):
    # Whole sonata/quartet, not random adjacent windows.
    if source=="ABC":return name.split("_")[0]
    if source in ("mozart_piano_sonatas","beethoven_piano_sonatas"):
        return name.split("-")[0]
    if source=="bach_en_fr_suites":
        m=re.match(r"BWV\d+",name,re.I)
        if m:return m[0]
    if source=="jc_bach_sonatas":
        m=re.match(r".*?op\d+no\d+",name,re.I)
        if m:return m[0]
    # Individual character pieces (including the months of The Seasons).
    # Shared thematic material across a cycle is not ruled out.
    return name
def get_source(src,root):
    dst=root/src["name"]
    if not dst.exists():
        dst.mkdir(parents=True)
        subprocess.run(["git","init","-q",str(dst)],check=True)
        subprocess.run(["git","-C",str(dst),"fetch","--depth=1",src["url"],src["revision"]],check=True)
        subprocess.run(["git","-C",str(dst),"checkout","-q","--detach","FETCH_HEAD"],check=True)
    actual=subprocess.check_output(["git","-C",str(dst),"rev-parse","HEAD"],text=True).strip()
    if actual!=src["revision"]:raise ValueError("unverified corpus revision "+actual)
    return dst
def dataset(root,manifest):
    train=[];valid=[];stats=[]
    for si,src in enumerate(manifest["sources"]):
        dest=get_source(src,root);rows=[];skipped=[]
        for h in sorted((dest/"harmonies").glob("*.harmonies.tsv")):
            name=h.name.removesuffix(".harmonies.tsv")
            n=dest/"notes"/(name+".notes.tsv")
            if not n.exists():skipped.append(name);continue
            seq=extract(h,n)
            if len(seq)>=8:rows.append((name,seq))
            else:skipped.append(name)
        groups=sorted({work_group(src["name"],n) for n,_ in rows},
                      key=lambda z:hashlib.sha256((src["name"]+z).encode()).hexdigest())
        if len(groups)<3:raise ValueError("insufficient independent groups: "+src["name"])
        held=set(groups[::5]);stage=STAGES.index(src["stage"])
        tr=[(stage,si,n,s) for n,s in rows if work_group(src["name"],n) not in held]
        va=[(stage,si,n,s) for n,s in rows if work_group(src["name"],n) in held]
        train+=tr;valid+=va
        info=dict(source=src["name"],train_pieces=len(tr),validation_pieces=len(va),
                  train_events=sum(len(q[3]) for q in tr),validation_events=sum(len(q[3]) for q in va),
                  train_groups=sorted(set(groups)-held),validation_groups=sorted(held),skipped=skipped)
        stats.append(info)
        print("CORPUS",json.dumps(info),flush=True)
    return train,valid,stats
def vocab(train):
    voc=[]
    for j in range(len(FIELDS)):
        c=collections.Counter(row[j] for _,_,_,s in train for row in s)
        # Vocabulary from training partitions only. Future-stage symbol inventory
        # is known but its sequences/weights are not trained until that stage.
        voc.append(["<PAD>","<UNK>"]+[k for k,v in c.most_common(384) if v>=2 and k not in ("<PAD>","<UNK>")])
    return voc
def encode(rows,voc):
    maps=[{s:i for i,s in enumerate(v)} for v in voc];out=collections.defaultdict(list)
    for stage,src,name,seq in rows:
        x=torch.tensor([[m.get(k,1) for m,k in zip(maps,r)] for r in seq])
        # Entire piece split before chunking; no cross-work transitions.
        for a in range(0,len(x)-1,64):
            z=x[a:a+65]
            if len(z)>=2:out[stage].append((src,z))
    return out
class Grammar(nn.Module):
    def __init__(self,sizes,ns):
        super().__init__()
        self.emb=nn.ModuleList(nn.Embedding(n,12,padding_idx=0) for n in sizes)
        self.style=nn.Embedding(ns,24)
        self.gru=nn.GRU(len(sizes)*12+24,128,2,batch_first=True,dropout=.15)
        self.norm=nn.LayerNorm(128)
        self.head=nn.ModuleList(nn.Linear(128,n) for n in sizes)
    def forward(self,x,style):
        z=torch.cat([e(x[:,:,j]) for j,e in enumerate(self.emb)]+[self.style(style)[:,None,:].expand(-1,x.shape[1],-1)],-1)
        h,_=self.gru(z);h=self.norm(h)
        return [f(h) for f in self.head]
def batches(items,rng,shuffle):
    ids=list(range(len(items)))
    if shuffle:rng.shuffle(ids)
    for k in range(0,len(ids),24):
        group=[items[i] for i in ids[k:k+24]]
        n=max(len(z) for _,z in group)
        x=torch.zeros((len(group),n,len(FIELDS)),dtype=torch.long)
        for j,(_,z) in enumerate(group):x[j,:len(z)]=z
        yield x,torch.tensor([s for s,_ in group])
def epoch(model,items,rng,opt=None):
    model.train(opt is not None);losses=np.zeros(len(FIELDS));count=0;unknown=np.zeros(len(FIELDS))
    with torch.set_grad_enabled(opt is not None):
        for x,st in batches(items,rng,opt is not None):
            y=x[:,1:];pred=model(x[:,:-1],st);n=int((y[:,:,0]!=0).sum())
            ll=[F.cross_entropy(p.flatten(0,1),y[:,:,j].flatten(),ignore_index=0,reduction="sum") for j,p in enumerate(pred)]
            loss=sum(ll)/(n*len(FIELDS))
            if opt:
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            losses+=np.array([float(z.detach()) for z in ll]);count+=n
            unknown+=(y==1).sum((0,1)).numpy()
    return dict(events=count,nll={k:float(v/max(1,count)) for k,v in zip(FIELDS,losses)},
                unknown_fraction={k:float(v/max(1,count)) for k,v in zip(FIELDS,unknown)})
def balanced(items,rng,limit):
    groups=collections.defaultdict(list)
    for src,z in items:groups[src].append((src,z))
    n=max(1,limit//len(groups));out=[]
    for g in groups.values():
        out+=rng.sample(g,min(n,len(g)))
    return out
def self_test():
    assert MANIFEST.is_file(), f"Missing corpus manifest: {MANIFEST}"
    assert len(json.loads(MANIFEST.read_text(encoding="utf-8"))["sources"]) >= len(STAGES)
    assert tonic_pc("f#")==6 and tonic_pc("Bb")==10
    assert work_group("ABC","n01op18-1_01")=="n01op18-1"
    assert work_group("beethoven_piano_sonatas","01-2")=="01"
    assert work_group("mozart_piano_sonatas","K279-1")=="K279"
    x=torch.tensor([[2]*len(FIELDS),[3]*len(FIELDS),[2]*len(FIELDS)])
    m=Grammar([4]*len(FIELDS),1);opt=torch.optim.AdamW(m.parameters(),lr=.001)
    before=m.head[0].weight.detach().clone()
    r=epoch(m,[(0,x)],random.Random(0),opt)
    assert r["events"]==2 and not torch.equal(before,m.head[0].weight)
    assert math.isfinite(r["nll"]["chord"])
    print("PASS: work grouping, feature vocabulary and gradient update",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,default=Path("history-corpora"));ap.add_argument("--out",type=Path,default=Path("history-research"));ap.add_argument("--seed",type=int,default=20261216);a=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    self_test()
    manifest=json.loads(MANIFEST.read_text(encoding="utf-8"));tr,va,stats=dataset(a.data,manifest)
    voc=vocab(tr);train=encode(tr,voc);valid=encode(va,voc)
    if any(not train[i] or not valid[i] for i in range(len(STAGES))):raise ValueError("stage has no usable data")
    a.out.mkdir(parents=True,exist_ok=False)
    model=Grammar([len(v) for v in voc],len(manifest["sources"]))
    history=[]
    for stage,name in enumerate(STAGES):
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        before={STAGES[i]:epoch(model,valid[i],rng) for i in range(stage+1)}
        print("STAGE BEFORE",name,json.dumps(before),flush=True)
        best=float("inf");best_state=None;best_epoch=0
        for e in range(EPOCHS[stage]):
            current=balanced(train[stage],rng,1800)
            # Replay earlier styles equally. Current stage remains majority.
            replay=[]
            for i in range(stage):
                replay+=balanced(train[i],rng,max(1,len(current)//max(1,2*stage)))
            train_report=epoch(model,current+replay,rng,opt)
            report={STAGES[i]:epoch(model,valid[i],rng) for i in range(stage+1)}
            item=dict(stage=name,epoch=e+1,current_chunks=len(current),replay_chunks=len(replay),train=train_report,validation=report)
            # Select using validation only, with a penalty for forgetting earlier styles.
            penalty=sum(max(0.,report[k]["nll"]["chord"]-before[k]["nll"]["chord"]) for k in STAGES[:stage])/max(1,stage)
            score=report[name]["nll"]["chord"]+.5*penalty
            item["selection_score"]=score
            if score<best:
                best=score;best_epoch=e+1;best_state=copy.deepcopy(model.state_dict())
            history.append(item)
            print("EPOCH",name,e+1,"chord_nll",{k:round(v["nll"]["chord"],4) for k,v in report.items()},flush=True)
        model.load_state_dict(best_state)
        print("BEST",name,best_epoch,best,flush=True)
        torch.save(dict(stage=name,fields=FIELDS,vocab=voc,sources=manifest,state=model.state_dict(),best_epoch=best_epoch,selection_score=best),
                   a.out/(name+".pt"))
        (a.out/"history.json").write_text(json.dumps(dict(corpus=stats,history=history,sources=manifest),indent=2),encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research only. DCML annotated scores and harmony data are CC BY-NC-SA 4.0. See sources and citations in history.json and repository research/history/README.md. Checkpoint rights require review before any independent product distribution. No raw scores included.\n")
    print("PASS: completed historical grammar curriculum",flush=True)
if __name__=="__main__":main()
