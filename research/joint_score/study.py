#!/usr/bin/env python3
"""Trial 17: causal joint polyphonic score model.
One chronological note-event stream, no separate melody/chord decoders.
Research only: pinned DCML scores and S3.
"""
import argparse, collections, copy, hashlib, json, math, random, re, subprocess, sys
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
from lines import s3_checkout,read,PERC
GRID=12
MAX_DELTA=192
MAX_DUR=384
PARTS=48
CTX=256
STAGES=("baroque","classical","beethoven","romantic","tchaikovsky","late","impression")
NEW=[
    ("late","liszt_pelerinage","f1cfd308adba5763aad3a18885eac48d42449fc4"),
    ("late","wagner_overtures","fe316b6ce8ba1e5f5ee01a01b323f3d13a876382"),
    ("impression","debussy_suite_bergamasque","322ece590e536924308a551a69d9c1520248d3d5"),
    ("impression","ravel_piano","5a97ccee5383a87dc38688733a59dba499ef44d9")]
SF="/usr/share/sounds/sf2/TimGM6mb.sf2"
STYLES= [s["name"] for s in json.loads((ROOT/"research/history/sources.json").read_text())["sources"]]+[s[1] for s in NEW]+["beethoven9","tchaikovsky6"]
# Event fields: elapsed time since previous attack, part, MIDI pitch, duration,
# onset's location within measure, measure duration. Simultaneous attacks have dt=0.
SIZES=(MAX_DELTA+1,PARTS,128,MAX_DUR+1,193,193)
def quant(x):
    return int(round(float(x)*GRID))
def merge_ties(notes):
    # DCML tied=1 starts, tied=0 continues, tied=-1 ends. Merge only
    # contiguous same-pitch, same-voice segments; ordinary repeats stay separate.
    out=[];pending={}
    for t,v,p,d,phase,meter,tie in sorted(notes,key=lambda q:(q[0],q[1],q[2])):
        k=(v,p)
        j=pending.get(k)
        if tie in ("0","-1") and j is not None and out[j][0]+out[j][3]==t:
            out[j][3]+=d
            if tie=="-1":pending.pop(k,None)
        else:
            pending.pop(k,None)
            out.append([t,v,p,d,phase,meter])
            if tie=="1":pending[k]=len(out)-1
    return out
def encode(notes):
    if not notes:return np.zeros((0,6),np.int16)
    rows=[];prev=0;offset=min(0,min(q[0] for q in notes))
    last={}
    # Coalesce simultaneous duplicate noteheads in a single part; preserve
    # distinct voices and pitches, and repeated attacks at subsequent times.
    for t,v,p,d,phase,meter in sorted(notes,key=lambda q:(q[0],q[1],q[2])):
        t-=offset
        if not(0<=v<PARTS and 0<=p<128 and d>0):continue
        if (t,v,p) in last:
            j=last[t,v,p];rows[j][3]=min(MAX_DUR,max(rows[j][3],d));continue
        if t-prev>MAX_DELTA:
            # Split at unusually long rests rather than invent timing.
            return None
        last[t,v,p]=len(rows)
        rows.append([t-prev,v,p,min(d,MAX_DUR),max(0,min(192,phase)),max(1,min(192,meter))]);prev=t
    return np.asarray(rows,np.int16).reshape(-1,6)
def dcml(path):
    data=read_tsv(path)
    pairs=sorted({(int(r["staff"]),int(r["voice"])) for r in data if str(r.get("staff","")).isdigit() and str(r.get("voice","")).isdigit()})
    mapping={k:i for i,k in enumerate(pairs)};notes=[]
    if len(mapping)>PARTS:return None
    for r in data:
        t=num(r.get("quarterbeats"));d=num(r.get("duration_qb"));p=num(r.get("midi"));on=num(r.get("mc_onset"))
        if t is None or d is None or p is None or d<=0 or r.get("gracenote"):continue
        try:v=mapping[int(r["staff"]),int(r["voice"])]
        except (KeyError,ValueError):continue
        m=re.fullmatch(r"(\d+)/(\d+)",r.get("timesig",""))
        meter=quant(int(m[1])*4/int(m[2])) if m and int(m[2]) else 48
        phase=quant(4*on) if on is not None else quant(t)%max(1,meter)
        notes.append((quant(t),v,int(p),max(1,quant(t+d)-quant(t)),phase,meter,str(r.get("tied") or "")))
    return encode(merge_ties(notes))
def s3(root,name):
    folder=root/name/"annotations";files=sorted(p for p in (folder/"note").glob("*.csv") if not PERC.search(p.stem))
    if len(files)>PARTS:return None
    down=sorted({quant(r["onset"]) for r in read(folder/"temporal_attributes/downbeat.csv")})
    if not down:return None
    notes=[]
    for v,p in enumerate(files):
        for r in read(p):
            t=quant(r["onset"]);d=max(1,quant(r["offset"])-t);pitch=int(float(r["midi_number"]))
            k=max(0,int(np.searchsorted(down,t,side="right"))-1)
            meter=down[k+1]-down[k] if k+1<len(down) else down[k]-down[max(0,k-1)]
            notes.append((t,v,pitch,d,max(0,t-down[k]),meter or 48))
    return encode(notes)
def split_pieces(pieces,source):
    groups=sorted({work_group(source,n) for n,_ in pieces},key=lambda n:hashlib.sha256((source+n).encode()).hexdigest())
    if len(groups)<2:raise ValueError("insufficient independent groups "+source)
    held=set(groups[::5])
    return [q for q in pieces if work_group(source,q[0]) not in held],[q for q in pieces if work_group(source,q[0]) in held]
def corpus(root):
    manifest=json.loads((ROOT/"research/history/sources.json").read_text())["sources"]
    manifest += [dict(stage=st,name=n,revision=rev,url="https://github.com/DCMLab/"+n) for st,n,rev in NEW]
    tr=[];va=[];reports=[]
    def record(source,stage,pieces,skipped):
        sid=STYLES.index(source);st=STAGES.index(stage);a,b=split_pieces(pieces,source)
        tr.extend((st,sid,n,q) for n,q in a);va.extend((st,sid,n,q) for n,q in b)
        row=dict(source=source,train_pieces=len(a),validation_pieces=len(b),train_notes=sum(len(q) for _,q in a),validation_notes=sum(len(q) for _,q in b),held=[n for n,_ in b],skipped=skipped)
        reports.append(row);print("CORPUS",json.dumps(row),flush=True)
    for src in manifest:
        folder=get_source(src,root/"dcml");pieces=[];skipped=[]
        for p in sorted((folder/"notes").glob("*.notes.tsv")):
            q=dcml(p);name=p.name.removesuffix(".notes.tsv")
            if q is None or len(q)<32:skipped.append(name);continue
            pieces.append((name,q))
        record(src["name"],src["stage"],pieces,skipped)
    sr=s3_checkout(root/"s3")
    for prefix,source,stage in (("be","beethoven9","beethoven"),("tc","tchaikovsky6","tchaikovsky")):
        pieces=[];skipped=[]
        for i in range(1,5):
            name=prefix+str(i);q=s3(sr,name)
            if q is None or len(q)<32:skipped.append(name);continue
            pieces.append((name,q))
        record(source,stage,pieces,skipped)
    return tr,va,reports
class Joint(nn.Module):
    def __init__(self,width=128,layers=4):
        super().__init__()
        self.width=width;self.layers=layers
        self.emb=nn.ModuleList(nn.Embedding(n,width) for n in SIZES)
        self.style=nn.Embedding(len(STYLES),width);self.position=nn.Embedding(CTX,width)
        layer=nn.TransformerEncoderLayer(width,4,width*3,.10,activation="gelu",batch_first=True,norm_first=True)
        self.net=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False);self.norm=nn.LayerNorm(width)
        self.head=nn.ModuleList(nn.Linear(width,n) for n in SIZES[:4])
        self.cond=nn.ModuleList(nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.LayerNorm(width)) for _ in range(3))
    def hidden(self,x,style):
        n=x.shape[1]
        h=sum(e(x[:,:,j]) for j,e in enumerate(self.emb))/math.sqrt(len(SIZES))
        h=h+self.style(style)[:,None,:]+self.position(torch.arange(n,device=x.device))[None,:,:]
        causal=torch.ones((n,n),dtype=torch.bool,device=x.device).triu(1)
        return self.norm(self.net(h,mask=causal))
    def logits(self,h,y):
        # Factorized joint probability within a single note event. All
        # earlier notes in every part share the same causal attention.
        out=[]
        for j,head in enumerate(self.head):
            out.append(head(h))
            if j<3:h=self.cond[j](torch.cat([h,self.emb[j](y[:,:,j])],-1))
        return out
def windows(rows,stride=CTX):
    result=[]
    for st,sid,name,q in rows:
        for i in range(0,len(q)-1,stride):
            v=q[i:i+CTX+1]
            if len(v)>=32:result.append((st,sid,v))
    return result
def batch(items,device):
    n=max(len(q)-1 for _,_,q in items)
    x=np.zeros((len(items),n,6),np.int64);y=x.copy();m=np.zeros((len(items),n),bool)
    for i,(_,_,q) in enumerate(items):
        l=len(q)-1;x[i,:l]=q[:-1];y[i,:l]=q[1:];m[i,:l]=True
    return torch.tensor(x,device=device),torch.tensor(y,device=device),torch.tensor(m,device=device),torch.tensor([s for _,s,_ in items],device=device)
def epoch(model,items,device,rng,opt=None,batch_size=8):
    model.train(opt is not None);ids=list(range(len(items)))
    if opt:rng.shuffle(ids)
    sums=np.zeros(4);correct=np.zeros(4);cnt=0
    with torch.set_grad_enabled(opt is not None):
        for i in range(0,len(ids),batch_size):
            x,y,m,style=batch([items[j] for j in ids[i:i+batch_size]],device)
            h=model.hidden(x,style);logits=model.logits(h,y)
            loss=0;count=int(m.sum())
            for j,p in enumerate(logits):
                ce=F.cross_entropy(p.transpose(1,2),y[:,:,j],reduction="none")
                v=(ce*m).sum();loss+=v/count
                sums[j]+=float(v.detach());correct[j]+=int(((p.argmax(-1)==y[:,:,j])&m).sum())
            if opt:opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            cnt+=count
    if not cnt:raise ValueError("empty epoch")
    return dict(nll=float(sums.sum()/cnt),field_nll=(sums/cnt).tolist(),accuracy=(correct/cnt).tolist(),notes=cnt)
def train(tr,va,out,device,args):
    rng=random.Random(20261216);torch.manual_seed(20261216)
    model=Joint(args.width,args.layers).to(device);tw=windows(tr);vw=windows(va);history=[]
    for st,stage in enumerate(STAGES):
        new=[q for q in tw if q[0]==st];replay=[q for q in tw if q[0]<st]
        if not new:raise ValueError("empty stage "+stage)
        opt=torch.optim.AdamW(model.parameters(),lr=.0006 if st==0 else .0003,weight_decay=.02)
        best=float("inf");state=None;be=0
        for e in range(args.epochs):
            # Balance sources, including symphony vs piano, and rehearse old
            # stages. Fixed budget per epoch; do not oversample long works exclusively.
            pool=[];styles=sorted({q[1] for q in new})
            for sid in styles:
                group=[q for q in new if q[1]==sid]
                pool+=rng.choices(group,k=max(1,args.samples//len(styles)))
            if replay:
                old=sorted({q[1] for q in replay})
                for sid in old:
                    g=[q for q in replay if q[1]==sid]
                    pool+=rng.choices(g,k=max(1,args.samples//(2*len(old))))
            a=epoch(model,pool,device,rng,opt,args.batch)
            v={}
            for k in range(st+1):
                g=[q for q in vw if q[0]==k]
                # Deterministic fixed held-out subset, never used for updates.
                rr=random.Random(2026+k);subset=rr.sample(g,min(len(g),args.val_samples))
                v[STAGES[k]]=epoch(model,subset,device,rng,batch_size=args.batch)
            score=v[stage]["nll"]+.5*np.mean([r["nll"] for r in v.values()])
            row=dict(stage=stage,epoch=e+1,train=a,validation=v,score=float(score));history.append(row)
            print("EPOCH",json.dumps(row),flush=True)
            if score<best:best=score;be=e+1;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if e+1-be>=3:break
        model.load_state_dict(state)
        torch.save(dict(state=state,width=args.width,layers=args.layers,styles=STYLES,stage=stage,best_epoch=be,grid=GRID),out/(stage+".pt"))
        print("BEST",stage,be,best,flush=True)
    (out/"training.json").write_text(json.dumps(history,indent=2))
    return model.eval()
def sample(logits,rng,temp=.8,mask=None,k=12):
    z=logits.float().cpu()
    if mask is not None:z=z.masked_fill(~mask,-torch.inf)
    if not torch.isfinite(z).any():raise ValueError("no legal event")
    v,ids=z.topk(min(k,z.numel()))
    return int(ids[torch.multinomial((v/temp).softmax(0),1,generator=rng)])
def seed_notes(path):
    midi=pm.PrettyMIDI(str(path));step=60/96/GRID;notes=[]
    for v,ins in enumerate(midi.instruments):
        for n in ins.notes:
            t=round(n.start/step);d=round((n.end-n.start)/step)
            if 0<=t<96:
                # Original Trial 14 two-bar prefix, cut cleanly at boundary.
                notes.append([t,v,n.pitch,max(1,min(d,96-t)),t%48,48])
    q=encode(notes);assert q is not None and len(q)>0
    return q
@torch.inference_mode()
def generate(model,prefix,sid,bars,seed,device):
    # Entire score continuation: no fixed melody/reharmonization or chord rules.
    rng=torch.Generator().manual_seed(seed);q=prefix.tolist();t=sum(r[0] for r in q);end=bars*48
    active={};at=0
    for dt,v,p,d,_,_ in q:
        at+=dt;active[v,p]=at+d
    for _ in range(1800):
        x=torch.tensor([q[-CTX:]],device=device);h=model.hidden(x,torch.tensor([sid],device=device))[:,-1,:]
        # Score syntax constraints only: bounded same-onset multiplicity,
        # canonical part/pitch order, no overlapping same-part same-pitch notes.
        simultaneous=sum(1 for r in reversed(q) if r[0]==0)
        # Count only the trailing zero-delta run.
        simultaneous=0
        for r in reversed(q):
            if r[0]!=0:break
            simultaneous+=1
        dt_mask=torch.ones(SIZES[0],dtype=torch.bool)
        if simultaneous>=20:dt_mask[0]=False
        # The seed is immutable, and new notes start after its two-bar boundary.
        if len(q)==len(prefix):
            dt_mask[:max(0,96-t)]=False
        dt=sample(model.head[0](h)[0],rng,mask=dt_mask)
        nt=t+dt
        if nt>=end:break
        h=model.cond[0](torch.cat([h,model.emb[0](torch.tensor([dt],device=device))],-1))
        prev_v,prev_p=q[-1][1:3]
        allowed=torch.ones(PARTS,dtype=torch.bool)
        if dt==0:
            allowed[:prev_v]=False
            if prev_p>=127:allowed[prev_v]=False
        for v in range(PARTS):
            start=prev_p+1 if dt==0 and v==prev_v else 0
            if not any(active.get((v,p),-1)<=nt for p in range(start,128)):allowed[v]=False
        if not allowed.any():break
        v=sample(model.head[1](h)[0],rng,mask=allowed)
        h=model.cond[1](torch.cat([h,model.emb[1](torch.tensor([v],device=device))],-1))
        pmask=torch.tensor([active.get((v,p),-1)<=nt and not(dt==0 and v==prev_v and p<=prev_p) for p in range(128)])
        p=sample(model.head[2](h)[0],rng,mask=pmask)
        h=model.cond[2](torch.cat([h,model.emb[2](torch.tensor([p],device=device))],-1))
        dm=torch.ones(MAX_DUR+1,dtype=torch.bool);dm[0]=False;dm[end-nt+1:]=False
        d=sample(model.head[3](h)[0],rng,mask=dm)
        q.append([dt,v,p,d,nt%48,48]);active[v,p]=nt+d;t=nt
    return np.asarray(q,np.int16)
def note_stats(q,prefix_count,bars):
    t=np.cumsum(q[:,0].astype(int));g=q[prefix_count:];tt=t[prefix_count:]
    return dict(generated_notes=len(g),parts=len(set(g[:,1].tolist())),last_onset=int(tt[-1]) if len(tt) else 0,
                duration_ticks=bars*48,simultaneous_fraction=float(np.mean(g[:,0]==0)) if len(g) else 0.,
                mean_duration=float(np.mean(g[:,3])/GRID) if len(g) else 0.)
def render(q,bars,ident,out):
    step=60/96/GRID;m=pm.PrettyMIDI(initial_tempo=96);m.time_signature_changes=[pm.TimeSignature(4,4,0)]
    t=0;parts={}
    # Common piano timbre intentionally isolates score quality rather than
    # assigning arbitrary orchestration to learned staff indices.
    for dt,v,p,d,_,_ in q.tolist():
        t+=dt
        if v not in parts:parts[v]=pm.Instrument(0,name="Part "+str(v))
        parts[v].notes.append(pm.Note(73,p,t*step,(t+d)*step))
    # MIDI can represent up to 15 melodic channels per port. All voices use
    # the same piano program; combine into one instrument for audio if needed.
    m.instruments=list(parts.values())
    f=out/"midi"/(ident+".mid");w=out/(ident+".wav");a=out/"audio"/(ident+".mp3")
    m.write(str(f))
    # Keep exact logical score separately even if MIDI channel sharing occurs.
    np.save(out/"events"/(ident+".npy"),q)
    subprocess.run(["fluidsynth","-ni","-R","0","-C","0","-g","0.5","-r","44100","-F",str(w),SF,str(f)],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(w),"-af","apad,loudnorm=I=-18:TP=-1.5:LRA=11","-t",str(bars*60/96*4+.35),"-c:a","libmp3lame","-b:a","160k",str(a)],check=True);w.unlink()
    dur=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(a)],text=True))
    assert abs(dur-bars*60/96*4)<.8
    return dict(id=ident,genre=ident,audio="audio/"+a.name,midi="midi/"+f.name,duration=dur)
def self_test(device):
    raw=[(0,0,60,12,0,48,"1"),(12,0,60,12,12,48,"-1"),(0,1,64,24,0,48,""),(24,0,60,12,24,48,"")]
    q=encode(merge_ties(raw));assert q[:,0].tolist()==[0,0,24] and q[0,3]==24 and q[2,2]==60
    assert q.shape==(3,6)
    model=Joint(64,1).to(device)
    x=torch.tensor(q.astype(int),device=device).unsqueeze(0);s=torch.tensor([0],device=device)
    model.eval()
    h=model.hidden(x,s);z=x.clone();z[0,2,2]=61
    assert torch.allclose(h[:,:2],model.hidden(z,s)[:,:2],atol=1e-5),"causal leak"
    y=model.logits(h,x);assert [p.shape[-1] for p in y]==list(SIZES[:4])
    sum(p.mean() for p in y).backward()
    print("PASS: tie/rearticulation, simultaneous voices, causal attention, joint-event gradient",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",type=Path,required=True);p.add_argument("--data",type=Path,default=Path("joint-corpora"));p.add_argument("--out",type=Path,default=Path("joint-score-audition"))
    p.add_argument("--epochs",type=int,default=4);p.add_argument("--samples",type=int,default=160);p.add_argument("--val-samples",type=int,default=32);p.add_argument("--width",type=int,default=128);p.add_argument("--layers",type=int,default=4);p.add_argument("--batch",type=int,default=8)
    a=p.parse_args();torch.set_num_threads(min(8,max(1,__import__("os").cpu_count() or 2)))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DEVICE",device,flush=True);self_test(device)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("audio","midi","events"):(a.out/d).mkdir()
    tr,va,reports=corpus(a.data);(a.out/"corpus.json").write_text(json.dumps(reports,indent=2))
    model=train(tr,va,a.out,device,a);tracks=[]
    for g in (1,2):
        base=a.previous/"midi"/f"group{g:02d}_beethoven9_joint.mid";prefix=seed_notes(base)
        for name in ("bach_en_fr_suites","beethoven9","tchaikovsky6","wagner_overtures","debussy_suite_bergamasque","ravel_piano"):
            sid=STYLES.index(name);seed=20261216+g*100+sid
            q=generate(model,prefix,sid,8,seed,device)
            assert np.array_equal(q[:len(prefix)],prefix),"prefix altered"
            met=note_stats(q,len(prefix),8)
            # Do not silently select among generations by hand-crafted music scores.
            ident=f"group{g:02d}_{name}"
            row=render(q,8,ident,a.out);row.update(model=name,seed=seed,pair=str(g),metrics=met)
            tracks.append(row);print("VALID",ident,json.dumps(met),flush=True)
    payload=dict(version=1,batch="joint-score-17",tracks=tracks,research_only=True,fields=["delta","part","pitch","duration","bar_phase","bar_length"],grid=GRID)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research only. DCML CC BY-NC-SA 4.0; S3 repository MIT, verify score rights. Quantized note-event representation; see COMPOSER-TRIAL-17.md.\n")
    assert len(tracks)==12;print("PASS: 12 joint score continuations",flush=True)
if __name__=="__main__":main()
