#!/usr/bin/env python3
"""Trial 15: learned 4-bar trajectory planner plus frozen conditional note model.
Research: S3 Beethoven 9/Tchaikovsky 6. Not full movement composition.
"""
import argparse, copy, json, math, random, subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import pretty_midi as pm
from lines import Lines, RES, CLASSES, s3_checkout, s3_data, read, tick, candidate, changes
from audition import STEP, SF, events, penalty
ROOT=Path(__file__).resolve().parents[2]
# Normalized descriptors; all from score/annotations except heuristic line selection.
FIELDS=("lead_changes","counter_changes","lead_register","counter_register",
        "lead_coverage","counter_coverage","texture_density","handoff",
        "theme_recurrence","phrase_boundary","cadence_boundary","contour_return")
D=len(FIELDS)
def desc(lead,counter,texture):
    ans=[]
    for v in (lead,counter):
        ans.append(min(1,float((changes(v)&(v>0)).sum())/max(1,len(v)/4)/2))
    for v in (lead,counter):
        ans.append(float(np.mean(v[v>0]-1)/127) if np.any(v>0) else .5)
    ans.extend([float(np.mean(lead>0)),float(np.mean(counter>0)),float(texture)])
    return ans
def contour(v):
    # Eight normalized temporal samples, relative to first sounding sample.
    a=v[np.minimum(len(v)-1,np.floor(np.arange(8)*len(v)/8).astype(int))]
    if not np.any(a>0):return None
    first=a[a>0][0];return np.where(a>0,a-first,0)
def similarity(a,b):
    if a is None or b is None:return 0.
    return float(np.exp(-np.mean(np.abs(a-b))/4))
def extract_blocks(root,name,style):
    x,mel,beats,ff,meta=s3_data(root,name)
    p=root/name/"annotations/form"
    form=read(p/"form_analysis.csv");cad=read(p/"cadence.csv")
    phrase_ends=[tick(r["phrase offset"]) for r in form]
    cadence_ends=[tick(r["offset"]) for r in cad]
    rows=[];themes=[];contours=[];last=-1
    for i in range(0,len(beats)-4,4):
        a,b=beats[i],beats[i+4]
        if b-a<8:continue
        xx=x[a:b];mm=mel[a:b]
        rank=((xx>0)&mm).sum(0);main=int(rank.argmax()) if rank.max()>0 else -1
        lead=xx[:,main] if main>=0 else np.zeros(b-a,dtype=int)
        found=candidate(xx,mm)
        co=found[1] if found is not None else np.zeros(b-a,dtype=int)
        mid=(a+b)//2
        labels=[r["theme"].strip().lower() for r in form if tick(r["phrase onset"])<=mid<tick(r["phrase offset"])]
        theme=labels[-1] if labels else ""
        # Theme label recurrence is actual annotation recurrence, not an
        # assertion of identical notes; exclude generic structural labels.
        recurring=bool(theme and theme not in ("transition","intro","introduction","coda","closing part") and theme in themes[:-1])
        ct=contour(lead)
        ret=max((similarity(ct,z) for z in contours[:-1][-7:]),default=0.)
        feat=desc(lead,co,np.mean(xx>0))+[float(main>=0 and last>=0 and main!=last),float(recurring),
                    float(any(a<t<=b for t in phrase_ends)),float(any(a<t<=b for t in cadence_ends)),ret]
        rows.append(feat);themes.append(theme);contours.append(ct);last=main
    return np.array(rows,np.float32),dict(work=name,blocks=len(rows),form_rows=len(form),cadences=len(cad),**meta)
class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.style=nn.Embedding(2,12)
        self.gru=nn.GRU(D+12+2,64,2,batch_first=True,dropout=.15)
        self.head=nn.Linear(64,D)
    def forward(self,x,pos,style,h=None):
        y,h=self.gru(torch.cat([x,pos,self.style(style)[:,None,:].expand(-1,x.shape[1],-1)],-1),h)
        return self.head(y).sigmoid(),h
def examples(rows,style):
    # Contiguous block sequences, guard of 8 blocks on either side.
    # No overlapping train/validation windows. Same movement may recur.
    n=len(rows);lo=int(n*.65);hi=int(n*.85);tr=[];va=[]
    for k in range(n-2):
        for size in (4,8):
            end=k+size
            if end>n:continue
            isval=k>=lo and end<=hi
            istrain=end<=lo-4 or k>=hi+4
            if not(isval or istrain):continue
            seq=rows[k:end]
            pos=np.stack([np.arange(k+1,end)/max(1,n-1),np.arange(1,size)/7],1).astype(np.float32)
            item=(torch.tensor(seq[:-1]),torch.tensor(seq[1:]),torch.tensor(pos),style)
            (va if isval else tr).append(item)
    return tr,va
def run_epoch(model,items,rng,opt=None):
    model.train(opt is not None);tot=np.zeros(D);cnt=0;baseline=np.zeros(D)
    order=list(range(len(items)))
    if opt:rng.shuffle(order)
    # Batches of equal sequence length.
    with torch.set_grad_enabled(opt is not None):
        for length in (3,7):
            ids=[i for i in order if len(items[i][0])==length]
            for k in range(0,len(ids),32):
                g=[items[i] for i in ids[k:k+32]]
                x,y,pos,sty=zip(*g);x=torch.stack(x);y=torch.stack(y);pos=torch.stack(pos)
                pred,_=model(x,pos,torch.tensor(sty))
                sq=(pred-y).square()
                if opt:
                    opt.zero_grad();sq.mean().backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
                tot+=sq.detach().sum((0,1)).numpy();baseline+=(x-y).square().sum((0,1)).numpy()
                cnt+=y.shape[0]*y.shape[1]
    if not cnt:raise ValueError("empty trajectory split")
    return dict(mse=float(tot.sum()/cnt/D),persistence_mse=float(baseline.sum()/cnt/D),
                per_field={k:float(v/cnt) for k,v in zip(FIELDS,tot)},targets=cnt)
def train(root,out):
    rng=random.Random(20261216);torch.manual_seed(20261216)
    tr=[];va=[];reports=[]
    for style,prefix in enumerate(("be","tc")):
        for i in range(1,5):
            rows,meta=extract_blocks(root,prefix+str(i),style)
            a,b=examples(rows,style);tr+=a;va+=b
            reports.append(dict(**meta,training_windows=len(a),validation_windows=len(b)))
            print("FORM CORPUS",json.dumps(reports[-1]),flush=True)
    if not tr or not va:raise ValueError("no form examples")
    model=Planner();opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
    hist=[];best=float("inf");state=None;best_epoch=0
    groups=[[q for q in tr if q[3]==s] for s in range(2)]
    for e in range(35):
        pool=[]
        for g in groups:pool+=rng.choices(g,k=min(1500,max(map(len,groups))))
        a=run_epoch(model,pool,rng,opt)
        b={str(s):run_epoch(model,[q for q in va if q[3]==s],rng) for s in range(2)}
        score=sum(q["mse"] for q in b.values())/2
        hist.append(dict(epoch=e+1,train=a,validation=b,score=score))
        print("FORM EPOCH",e+1,round(score,6),flush=True)
        if score<best:best=score;state=copy.deepcopy(model.state_dict());best_epoch=e+1
        if e+1-best_epoch>=7:break
    model.load_state_dict(state);model.eval()
    torch.save(dict(state=state,fields=FIELDS,best_epoch=best_epoch),out/"planner.pt")
    (out/"training.json").write_text(json.dumps(dict(movements=reports,history=hist,best_epoch=best_epoch,fields=FIELDS),indent=2))
    return model
def read_segment(path):
    m=pm.PrettyMIDI(str(path))
    if len(m.instruments)!=5:raise ValueError("expected five Trial 14 parts")
    n=128;f=np.zeros((n,5),np.int64)
    for j,ins in enumerate(m.instruments):
        for q in ins.notes:
            a=max(0,round(q.start/STEP));b=min(n,max(a+1,round(q.end/STEP)))
            if b>a:f[a:b,j]=q.pitch+1
    return f
@torch.inference_mode()
def plan(model,base,style):
    n=len(base)//64
    seed=np.array(desc(base[:64,3],base[:64,4],np.mean(base[:64]>0))+[0,0,0,0,0],np.float32)
    rows=[seed];h=None
    for i in range(1,n):
        pred,h=model(torch.tensor(rows[-1]).view(1,1,D),torch.tensor([[[i/(n-1),min(1,i/7)]]],dtype=torch.float32),torch.tensor([style]),h)
        rows.append(pred[0,0].numpy())
    return np.array(rows)
def choose(logits,old,age,t,others,rng,kind,target,guide=0,motif=None):
    score=logits.clone().float()
    p=torch.arange(CLASSES)
    lo,hi=(55,84) if kind==0 else (48,79)
    score[(p>0)&((p-1<lo)|(p-1>hi))]=-torch.inf
    # Match learned descriptor only softly; pitch-change probability is a
    # proxy for density, not a learned onset-duration representation.
    density=float(target[kind]);coverage=float(target[4+kind]);register=127*float(target[2+kind])+1
    register=max(lo+1,min(hi+1,register))
    score[1:]-=.035*(p[1:]-register).abs()
    score[0]+=2*(.65-coverage)
    score[p!=old]+=1.8*(density-.25)
    if age<2:score[p!=old]-=2.0
    if age>12:score[old]-=.12*(age-12)
    if old:score[1:]-=.16*(p[1:]-old).abs().sub(4).clamp_min(0)
    for q in others:
        if not q:continue
        d=(p-q).remainder(12);d=torch.minimum(d,12-d)
        score[1:]-=((d[1:]==1).float()*(1.3 if t%4==0 else .6)+(d[1:]==2).float()*.35)
    if guide:score[1:]-=1.0*((p[1:]-guide).remainder(12)==0).float()
    if motif:
        # Original generated motif, transposed into the current register.
        score[1:]-=.35*(p[1:]-motif).abs()
    v,ids=score.topk(10)
    return int(ids[torch.multinomial((v/.8).softmax(0),1,generator=rng)])
@torch.inference_mode()
def generate(model,base,trajectory,style,seed):
    n=len(base);y=np.zeros((n,2),np.int64);old=np.zeros(2,dtype=int);age=np.full(2,4)
    h=None;rng=torch.Generator().manual_seed(seed)
    # Use a single learned handoff ranking to choose the interior transfer.
    # The forced transfer is an experimental rule, not a learned exact role label.
    switch=1+int(np.argmax(trajectory[1:-1,7])) if len(trajectory)>2 else 1
    recurrence=sorted(range(1,len(trajectory)),key=lambda i:float(trajectory[i,8]+trajectory[i,11]),reverse=True)[:max(1,len(trajectory)//3)]
    # Also reserve the final four bars as a reprise; explicit form rule.
    recur=set(recurrence)|{len(trajectory)-1}
    shifts={}
    for t in range(n):
        k=t//64;u=t%64;target=trajectory[k]
        ctx=np.zeros(18,np.float32)
        for q in base[t,:3]:
            if q:ctx[(q-1)%12]=1
        ctx[12]=(t%16)/16;ctx[13]=(t%4)/4;ctx[14]=.5;ctx[15]=(t//16%4)/3
        ctx[16]=u/63;ctx[17]=.25
        prev=torch.tensor(old.copy()).view(1,1,2)
        pred,_,h=model(prev,torch.tensor(ctx).view(1,1,-1),torch.tensor([style]),prev[:,:,0],h)
        # Retain initial and final original melodic anchors, but do not reset
        # hidden state at each 8-bar boundary.
        forced=(t==0 or t>=n-4)
        motif=None
        if k in recur and u<16 and y[u,0] and (k,0) in shifts:motif=int(y[u,0])+shifts[k,0]
        a=int(base[t,3]) if forced else choose(pred[0,0],int(old[0]),int(age[0]),t,base[t,:3],rng,0,target,motif=motif)
        c=model.counter(torch.cat([h[-1].view(1,1,-1),model.pitch(torch.tensor([[a]]))],-1))[0,0]
        motif2=None
        if k==switch and u<16 and y[u,0]:
            if (k,1) in shifts:motif2=int(y[u,0])+shifts[k,1]
        b=choose(c,int(old[1]),int(age[1]),t,list(base[t,:3])+[a],rng,1,target,guide=a,motif=motif2)
        if t>=n-4:b=0
        if u==0 and k and y[0,0]:
            if a:shifts[k,0]=a-int(y[0,0])
            if b:shifts[k,1]=b-int(y[0,0])
        y[t]=[a,b];age=np.where(y[t]==old,age+1,1);old=y[t].copy()
    return y,switch,sorted(recur)
def evaluate(y,base,trajectory):
    a,b=y.T;both=(a>0)&(b>0)
    clash=np.mean([penalty(int(b[t]),list(base[t,:3])+[int(a[t])],True)>1 for t in range(0,len(y),4) if b[t]]) if np.any(b[::4]) else 1.
    actual=np.array([desc(a[k:k+64],b[k:k+64],np.mean(base[k:k+64]>0)) for k in range(0,len(y),64)])
    return dict(lead_notes=len(list(events(a))),counter_notes=len(list(events(b))),joint_coverage=float(both.mean()),
                non_octave=float(np.mean((a[both]-b[both])%12!=0)) if both.any() else 0.,
                strong_clash=float(clash),density_error=float(np.mean((actual[:,:2]-trajectory[:,:2])**2)),
                reprise_similarity=similarity(contour(a[:16]),contour(a[-64:-48])),
                block_descriptors=actual.tolist())
def render(base,y,trajectory,switch,planned,ident,out):
    m=pm.PrettyMIDI(initial_tempo=96);m.time_signature_changes=[pm.TimeSignature(4,4,0)]
    lines=np.column_stack([base[:,:3],y])
    # The swap is assignment of melodic roles to flute and oboe, with a
    # transferred motif encouraged in the counterline at the handoff.
    if planned:
        lines[switch*64:,3:]=lines[switch*64:,3:][:,::-1].copy()
    for j,program in enumerate((42,48,48,73,68)):
        ins=pm.Instrument(program,name=("Bass","Tenor","Alto","Flute","Oboe")[j])
        for a,b,p in events(lines[:,j]):
            k=min(len(trajectory)-1,a//64)
            lead_inst=4 if planned and k>=switch else 3
            vel=(64,53,53,84,69)[j] if not planned else (64 if j==0 else 53 if j<3 else 84 if j==lead_inst else 69)
            if planned:
                # Learned score texture proxy drives modest dynamics;
                # not learned score dynamics or changed accompaniment pitches.
                vel=int(np.clip(vel+24*(trajectory[k,6]-.5),35,105))
            ins.notes.append(pm.Note(vel,p,a*STEP,(b-.02)*STEP))
        m.instruments.append(ins)
    f=out/"midi"/(ident+".mid");w=out/(ident+".wav");mp=out/"audio"/(ident+".mp3")
    m.write(str(f))
    check=pm.PrettyMIDI(str(f))
    assert len(check.time_signature_changes)==1 and len(check.instruments)==5
    for j in range(3):
        recovered=np.zeros(len(base),dtype=int)
        for note in check.instruments[j].notes:recovered[round(note.start/STEP):round(note.end/STEP)]=note.pitch+1
        assert np.array_equal(recovered,base[:,j]),"accompaniment pitch frames changed"
    subprocess.run(["fluidsynth","-ni","-R","0","-C","0","-g","0.6","-r","44100","-F",str(w),str(SF),str(f)],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(w),"-af","apad,loudnorm=I=-18:TP=-1.5:LRA=11","-t",str(len(base)*STEP+.35),"-c:a","libmp3lame","-b:a","160k",str(mp)],check=True)
    w.unlink()
    duration=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(mp)],text=True))
    assert abs(duration-len(base)*STEP)<.8
    return dict(id=ident,genre=ident,audio="audio/"+mp.name,midi="midi/"+f.name,duration=duration)
def self_test():
    x=np.tile([61,65,68,73,69],(128,1))
    p=Planner();v=plan(p,x,0);assert v.shape==(2,D)
    assert len(desc(x[:,3],x[:,4],.5))==7
    assert similarity(contour(x[:,3]),contour(x[:,3]))==1
    print("PASS: trajectory dimensions and contour metric",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--lines",type=Path,required=True);ap.add_argument("--previous",type=Path,required=True)
    ap.add_argument("--data",type=Path,default=Path("symphony-data"));ap.add_argument("--out",type=Path,default=Path("long-form-audition"));a=ap.parse_args()
    torch.set_num_threads(4);self_test();a.out.mkdir(parents=True,exist_ok=False);(a.out/"midi").mkdir();(a.out/"audio").mkdir()
    root=s3_checkout(a.data/"s3");planner=train(root,a.out)
    ck=torch.load(a.lines/"lines.pt",map_location="cpu",weights_only=False)
    model=Lines();model.load_state_dict(ck["state"]);model.eval()
    tracks=[]
    for style,label in enumerate(("beethoven9","tchaikovsky6")):
        pieces=[read_segment(a.previous/"midi"/f"group{i:02d}_{label}_joint.mid") for i in (1,2,3)]
        for bars,order in ((16,(0,1)),(32,(0,1,2,0))):
            base=np.concatenate([pieces[i] for i in order])
            trajectory=plan(planner,base,style);baseline=base[:,3:].copy()
            best=None
            for seed in range(6):
                y,sw,recur=generate(model,base,trajectory,style+1,20261216+seed*101+bars)
                met=evaluate(y,base,trajectory)
                if met["joint_coverage"]<.2 or met["counter_notes"]<8 or met["lead_notes"]<8:continue
                score=met["density_error"]+met["strong_clash"]-.25*met["non_octave"]-.2*met["reprise_similarity"]
                if best is None or score<best[0]:best=(score,y,sw,recur,met)
            if best is None:raise ValueError("no nontrivial long form candidate")
            _,y,sw,recur,met=best
            for kind,notes,stats in (("baseline",baseline,evaluate(baseline,base,trajectory)),("planned",y,met)):
                ident=f"{label}_{bars}bars_{kind}"
                row=render(base,notes,trajectory,sw,kind=="planned",ident,a.out)
                row.update(model=kind,seed=20261216,pair=f"{label}_{bars}",metrics=stats,
                           role_transfer_bar=sw*4+1 if kind=="planned" else None,
                           recurrence_blocks=recur if kind=="planned" else [],trajectory=trajectory.tolist())
                tracks.append(row);print("VALID",ident,json.dumps({k:v for k,v in stats.items() if k!="block_descriptors"}),flush=True)
    assert len(tracks)==8
    payload=dict(version=1,batch="symphony-long-form-15",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research only. Trial 12 DCML CC BY-NC-SA, Trial 13 S3 and Hauptstimme. Rights review before distribution. See COMPOSER-TRIAL-15.md.\n")
    print("PASS: eight matched long-form tracks",flush=True)
if __name__=="__main__":main()
