#!/usr/bin/env python3
"""Trial 16: later harmonic language without replacing accepted melodic lines.
Learn actual score pitch-class collections, not reduced triads.
Research-only NC corpus. No style-authenticity claims.
"""
import argparse, collections, copy, hashlib, itertools, json, math, random, sys, subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research/history"))
from curriculum import read_tsv,num,tonic_pc,get_source,work_group
sys.path.insert(0,str(ROOT/"research/symphony"))
from audition import STEP,SF
NEW=[["late","liszt_pelerinage","f1cfd308adba5763aad3a18885eac48d42449fc4"],["late","wagner_overtures","fe316b6ce8ba1e5f5ee01a01b323f3d13a876382"],["impression","debussy_suite_bergamasque","322ece590e536924308a551a69d9c1520248d3d5"],["impression","ravel_piano","5a97ccee5383a87dc38688733a59dba499ef44d9"]]
OLD_NAMES=("beethoven_piano_sonatas","chopin_mazurkas","tchaikovsky_seasons")
STYLE_NAMES=["beethoven","chopin","tchaikovsky"]+[s[1] for s in NEW]
N=128
def bits(pcs):return sum(1<<int(p) for p in set(pcs))
def pcs(mask):return [p for p in range(12) if mask&(1<<p)]
def extract(hpath,npath):
    hs=read_tsv(hpath);ns=read_tsv(npath)
    labels=[]
    for r in hs:
        t=num(r.get("quarterbeats"));d=num(r.get("duration_qb"));key=tonic_pc(str(r.get("globalkey") or ""))
        if t is not None and d is not None and d>0 and key is not None:labels.append((t,t+d,key))
    if not labels:return []
    notes=[]
    for r in ns:
        t=num(r.get("quarterbeats"));d=num(r.get("duration_qb"));p=num(r.get("midi"))
        if t is not None and d is not None and p is not None and d>0 and not r.get("gracenote"):
            notes.append((t,t+d,int(p)))
    if not notes:return []
    # Quarter-beat cell observations, on quarter-note grid. Preserve notes
    # sounding at the midpoint plus duration weights across the cell.
    # Top six pitch classes keeps extended sonorities, not a chord analysis.
    end=int(math.ceil(max(b for a,b,p in notes)));start=max(0,int(math.floor(min(a for a,b,p in notes))))
    weights=np.zeros((end-start,12),np.float32);low=np.full(end-start,128);high=np.full(end-start,-1)
    for a,b,p in notes:
        for t in range(max(start,int(math.floor(a))),min(end,int(math.ceil(b)))):
            overlap=max(0,min(b,t+1)-max(a,t))
            if overlap<=0:continue
            i=t-start;weights[i,p%12]+=overlap
            # Sounding register proxy across the cell.
            low[i]=min(low[i],p);high[i]=max(high[i],p)
    out=[];labels.sort();j=0
    for t in range(start,end):
        while j+1<len(labels) and labels[j+1][0]<=t+.5:j+=1
        a,b,k=labels[j];i=t-start
        if not a<=t+.5<b or high[i]<0:continue
        w=weights[i];rank=sorted(np.flatnonzero(w>0),key=lambda p:float(w[p]),reverse=True)
        bp=int(low[i])%12;lp=int(high[i])%12
        chosen=set(rank[:6]);chosen.add(bp);chosen.add(lp)
        if len(chosen)>6:
            for p in reversed(rank):
                if p in chosen and p not in (bp,lp):
                    chosen.remove(p)
                    if len(chosen)==6:break
        if not chosen:continue
        out.append((bits((p-k)%12 for p in chosen),(bp-k)%12,(lp-k)%12))
    return out
def corpus(root):
    old=json.loads((ROOT/"research/history/sources.json").read_text())["sources"]
    sources=[dict(next(s for s in old if s["name"]==name),stage="replay") for name in OLD_NAMES]
    sources += [dict(name=n,stage=st,url="https://github.com/DCMLab/"+n+".git",revision=rev) for st,n,rev in NEW]
    tr=[];va=[];report=[]
    for sid,src in enumerate(sources):
        folder=get_source(src,root);pieces=[]
        for h in sorted((folder/"harmonies").glob("*.harmonies.tsv")):
            name=h.name.removesuffix(".harmonies.tsv");n=folder/"notes"/(name+".notes.tsv")
            if not n.exists():continue
            seq=extract(h,n)
            if len(seq)>=16:pieces.append((name,seq))
        groups=sorted({work_group(src["name"],n) for n,_ in pieces},key=lambda k:hashlib.sha256(k.encode()).hexdigest())
        if len(groups)<2:raise ValueError("insufficient groups: "+src["name"])
        held=set(groups[::5])
        a=[(sid,n,s) for n,s in pieces if work_group(src["name"],n) not in held]
        b=[(sid,n,s) for n,s in pieces if work_group(src["name"],n) in held]
        tr+=a;va+=b
        row=dict(source=src["name"],stage=src["stage"],train_pieces=len(a),validation_pieces=len(b),train_cells=sum(len(s) for _,_,s in a),validation_cells=sum(len(s) for _,_,s in b),held=sorted(held),revision=src["revision"])
        report.append(row);print("CORPUS",json.dumps(row),flush=True)
    return tr,va,report
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.style=nn.Embedding(7,24)
        self.rnn=nn.GRU(12+12+12+24,96,2,batch_first=True,dropout=.15)
        self.chroma=nn.Linear(96,12);self.bass=nn.Linear(96,12)
    def forward(self,x,style,h=None):
        y,h=self.rnn(torch.cat([x,self.style(style)[:,None,:].expand(-1,x.shape[1],-1)],-1),h)
        return self.chroma(y),self.bass(y),h
def features(prev,lead):
    mask,bass,_=prev
    z=np.zeros(36,np.float32);z[pcs(mask)]=1;z[12+bass]=1;z[24+lead]=1
    return z
def windows(rows):
    result=[]
    for sid,name,seq in rows:
        for start in range(0,len(seq)-1,32):
            q=seq[start:start+33]
            if len(q)<2:continue
            x=np.array([features(a,b[2]) for a,b in zip(q,q[1:])])
            y=np.zeros((len(q)-1,12),np.float32)
            for i,b in enumerate(q[1:]):y[i,pcs(b[0])]=1
            result.append((sid,torch.tensor(x),torch.tensor(y),torch.tensor([b[1] for b in q[1:]])))
    return result
def epoch(model,items,rng,opt=None):
    model.train(opt is not None);order=list(range(len(items)))
    if opt:rng.shuffle(order)
    err=0.;count=0
    with torch.set_grad_enabled(opt is not None):
        for k in range(0,len(order),32):
            g=[items[i] for i in order[k:k+32]];n=max(len(x) for _,x,_,_ in g)
            x=torch.zeros((len(g),n,36));y=torch.zeros((len(g),n,12));b=torch.full((len(g),n),-100,dtype=torch.long)
            for j,(_,xx,yy,bb) in enumerate(g):x[j,:len(xx)]=xx;y[j,:len(xx)]=yy;b[j,:len(xx)]=bb
            m=b!=-100
            c,p,_=model(x,torch.tensor([s for s,_,_,_ in g]))
            loss=((F.binary_cross_entropy_with_logits(c,y,reduction="none").sum(-1)*m).sum()+F.cross_entropy(p.transpose(1,2),b,reduction="sum"))/m.sum()
            if opt:opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            err+=float(loss.detach())*int(m.sum());count+=int(m.sum())
    if not count:raise ValueError("empty validation set")
    return err/count
def train(tr,va,out):
    tw=windows(tr);vw=windows(va);rng=random.Random(20261216);torch.manual_seed(20261216)
    model=Model();hist=[];seen=[]
    for stage,ids,epochs in (("replay",[0,1,2],10),("late",[3,4],12),("impression",[5,6],12)):
        seen+=ids;opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
        best=float("inf");state=None;be=0
        for e in range(epochs):
            pool=[]
            for sid in seen:
                g=[q for q in tw if q[0]==sid]
                if not g:raise ValueError("empty training style")
                pool+=rng.choices(g,k=min(300,max(50,len(g))) if sid in ids else min(150,max(25,len(g)//2)))
            loss=epoch(model,pool,rng,opt)
            v={STYLE_NAMES[s]:epoch(model,[q for q in vw if q[0]==s],rng) for s in seen}
            score=sum(v[STYLE_NAMES[s]] for s in ids)/len(ids)+.35*sum(v[STYLE_NAMES[s]] for s in seen)/len(seen)
            hist.append(dict(stage=stage,epoch=e+1,train=loss,validation=v,score=score))
            print("EPOCH",stage,e+1,json.dumps(v),flush=True)
            if score<best:best=score;state=copy.deepcopy(model.state_dict());be=e+1
            if e+1-be>=4:break
        model.load_state_dict(state);torch.save(dict(state=state,stage=stage,styles=STYLE_NAMES,best_epoch=be),out/(stage+".pt"))
        print("BEST",stage,be,best,flush=True)
    return model.eval(),hist
def library(rows):
    d=collections.defaultdict(collections.Counter)
    for sid,_,seq in rows:
        for mask,bass,lead in seq:d[sid][mask,bass]+=1
    return d
def raster(ins):
    f=np.zeros(N,dtype=int)
    for q in ins.notes:
        a=max(0,round(q.start/STEP));b=min(N,max(a+1,round(q.end/STEP)))
        if b>a:f[a:b]=q.pitch+1
    return f
def voice(mask,bass,old,upper):
    # Four lower parts, flexible pitch-class sets. Melody/counterline cover
    # additional tones; score only a compact set of register-legal candidates.
    tones=pcs(mask)
    ranges=[range(36,55),range(48,65),range(55,72),range(60,77)]
    options=[]
    for j,r in enumerate(ranges):
        allowed=[p for p in r if p%12 in ([bass] if j==0 else tones)]
        options.append(sorted(allowed,key=lambda p:abs(p-old[j]))[:4])
    if not all(options):return None
    best=None
    for q in itertools.product(*options):
        if not all(q[i]<q[i+1] for i in range(3)):continue
        covered={p%12 for p in q}|{int(p)%12 for p in upper}
        miss=len(set(tones)-covered)
        cost=sum(abs(a-b) for a,b in zip(q,old))+.8*sum(max(0,abs(a-b)-7) for a,b in zip(q,old))+6*miss
        cost+=.6*sum(max(0,5-(q[i+1]-q[i])) for i in range(3))
        if best is None or cost<best[0]:best=(cost,q)
    return best
@torch.inference_mode()
def generate(model,lib,frames,sid,seed):
    rng=torch.Generator().manual_seed(seed);old=[43,55,60,64]
    h=None;previous=(bits([0,4,7]),0,0);plans=[]
    # Chroma/bass from the learned model plus observed sonority library.
    entries=list(lib[sid].most_common(600))
    for t in range(0,N,4):
        lead=frames[t:t+4,3];counter=frames[t:t+4,4]
        active=[int(p)-1 for p in np.r_[lead,counter] if p]
        lp=int(lead[lead>0][0]-1)%12 if np.any(lead>0) else previous[2]
        x=torch.tensor(features(previous,lp)).view(1,1,-1)
        c,b,h=model(x,torch.tensor([sid]),h)
        pos=F.logsigmoid(c[0,0]);neg=F.logsigmoid(-c[0,0]);bl=b[0,0].log_softmax(0)
        # Existing upper voices are immutable. Keep original cadence chords
        # at the last beat of each 4-bar group, as a control on musical form.
        forced=t in (0,60,124)
        if forced:
            ps=[int(p)-1 for p in frames[t] if p]
            bass=int(frames[t,0]-1)%12 if frames[t,0] else 0
            mask=bits([p%12 for p in ps]+[bass]);choices=[((mask,bass),1)]
        else:choices=entries
        scored=[]
        for (mask,bass),count in choices:
            z=torch.tensor([(mask>>i)&1 for i in range(12)],dtype=torch.bool)
            nll=float(torch.where(z,pos,neg).sum()+.8*bl[bass])
            compat=sum(1 for p in active if mask&(1<<(p%12)))/max(1,len(active))
            # Penalize clashes with held upper voices without banning
            # legitimate chromatic/extended chords.
            rank=nll+2.2*compat+.18*math.log1p(count)-.12*(bass!=previous[1])
            scored.append((rank,mask,bass))
        scored.sort(reverse=True);feasible=[]
        for rank,mask,bass in scored[:40]:
            v=voice(mask,bass,old,active)
            if v:
                cost,q=v
                feasible.append((rank-.045*cost,mask,bass,q))
        if not feasible:raise ValueError("no accompaniment voicing")
        feasible.sort(reverse=True);g=feasible[:min(8,len(feasible))]
        i=int(torch.multinomial(torch.tensor([s[0] for s in g]).div(.75).softmax(0),1,generator=rng))
        _,mask,bass,q=g[i]
        old=list(q);previous=(mask,bass,lp)
        plans.append(dict(tick=t,mask=mask,bass=bass,voicing=old.copy(),forced=forced))
    return plans
def render(base,plans,ident,out):
    m=pm.PrettyMIDI(initial_tempo=96);m.time_signature_changes=[pm.TimeSignature(4,4,0)]
    if plans is None:m.instruments=[copy.deepcopy(i) for i in base.instruments]
    else:
        for j,prog in enumerate((42,48,48,48)):
            ins=pm.Instrument(prog,name="Harmony "+str(j+1))
            # Tie adjacent repeated chord voices to avoid mechanical block reattacks.
            a=0
            while a<len(plans):
                b=a+1
                while b<len(plans) and plans[b]["voicing"][j]==plans[a]["voicing"][j]:b+=1
                ins.notes.append(pm.Note((64,48,48,44)[j],plans[a]["voicing"][j],a*4*STEP,(b*4-.02)*STEP))
                a=b
            m.instruments.append(ins)
        m.instruments.extend(copy.deepcopy(base.instruments[-2:]))
    f=out/"midi"/(ident+".mid");w=out/(ident+".wav");a=out/"audio"/(ident+".mp3")
    m.write(str(f));check=pm.PrettyMIDI(str(f))
    for orig,new in zip(base.instruments[-2:],check.instruments[-2:]):
        assert np.array_equal(raster(orig),raster(new)),"melodic line changed"
        assert [(n.pitch,round(n.start/STEP),round(n.end/STEP)) for n in orig.notes]==[(n.pitch,round(n.start/STEP),round(n.end/STEP)) for n in new.notes],"melodic events changed"
    subprocess.run(["fluidsynth","-ni","-R","0","-C","0","-g","0.6","-r","44100","-F",str(w),str(SF),str(f)],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(w),"-af","apad,loudnorm=I=-18:TP=-1.5:LRA=11","-t",str(N*STEP+.35),"-c:a","libmp3lame","-b:a","160k",str(a)],check=True);w.unlink()
    dur=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(a)],text=True))
    assert abs(dur-N*STEP)<.8
    return dict(id=ident,genre=ident,audio="audio/"+a.name,midi="midi/"+f.name,duration=dur)
def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",type=Path,required=True);p.add_argument("--out",type=Path,default=Path("late-harmony-audition"));p.add_argument("--data",type=Path,default=Path("late-corpora"));a=p.parse_args()
    torch.set_num_threads(4);assert pcs(bits([0,2,4,7,11]))==[0,2,4,7,11]
    assert voice(bits([0,4,7,11]),0,[48,55,64,71],[76]) is not None
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    tr,va,report=corpus(a.data);model,hist=train(tr,va,a.out);lib=library(tr)
    (a.out/"training.json").write_text(json.dumps(dict(corpus=report,history=hist,styles=STYLE_NAMES),indent=2))
    tracks=[]
    for group in range(1,4):
        label="beethoven9" if group%2 else "tchaikovsky6"
        base=pm.PrettyMIDI(str(a.previous/"midi"/f"group{group:02d}_{label}_joint.mid"))
        assert len(base.instruments)==5
        frames=np.stack([raster(i) for i in base.instruments],1)
        for sid in (-1,3,4,5,6):
            style="baseline" if sid<0 else STYLE_NAMES[sid]
            plan=None if sid<0 else generate(model,lib,frames,sid,20261216+group*100)
            row=render(base,plan,f"group{group:02d}_{style}",a.out)
            row.update(model=style,seed=20261216+group*100,pair=str(group),harmony=plan)
            tracks.append(row)
            print("VALID",row["id"],json.dumps(None if plan is None else dict(mean_collection_size=float(np.mean([len(pcs(q["mask"])) for q in plan])),extended_collections=sum(len(pcs(q["mask"]))>=4 for q in plan),distinct_collections=len({q["mask"] for q in plan}))),flush=True)
    assert len(tracks)==15
    payload=dict(version=1,batch="late-harmony-16",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research only. DCML annotated corpora CC BY-NC-SA 4.0; Trial 14 dependencies as documented. Verify rights before release. No raw scores included.\n")
    print("PASS: 15 matched later-harmony tracks with unchanged melodic events",flush=True)
if __name__=="__main__":main()
