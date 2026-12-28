#!/usr/bin/env python3
"""Trial 14: conditional orchestral lines on original Trial 12 material.
Research only, no source symphony excerpts in the output.
"""
import argparse, copy, json, math, subprocess
from pathlib import Path
import numpy as np
import pretty_midi as pm
import torch
from lines import Lines, CLASSES, RES
ROOT=Path(__file__).resolve().parents[2]
STYLES=(("beethoven5-8",0,"beethoven"),("beethoven9",1,"beethoven"),("tchaikovsky6",2,"tchaikovsky"))
STEP=60/96/RES
N=8*4*RES
SF=Path("/usr/share/sounds/sf2/TimGM6mb.sf2")
def raster(inst):
    x=np.zeros(N,dtype=np.int64);attacks=np.zeros(N,dtype=bool)
    for n in inst.notes:
        a=max(0,round(n.start/STEP));b=min(N,max(a+1,round(n.end/STEP)))
        if a<N and b>a:
            x[a:b]=n.pitch+1;attacks[a]=True
    return x,attacks
def load_base(path):
    midi=pm.PrettyMIDI(str(path))
    byname={i.name.lower():i for i in midi.instruments}
    names=("bass","tenor","alto","soprano")
    if not all(n in byname for n in names):raise ValueError("unexpected baseline parts: "+str(list(byname)))
    if len(midi.time_signature_changes)!=1 or (midi.time_signature_changes[0].numerator,midi.time_signature_changes[0].denominator)!=(4,4):raise ValueError("expected fixed 4/4")
    parts=[byname[n] for n in names]
    frames,attacks=zip(*(raster(p) for p in parts))
    return parts,np.stack(frames,1),np.stack(attacks,1)
def context(frames,t):
    # Other parts exclude the lead and generated counterline; the
    # fixed bass/tenor/alto are the shared accompaniment in all variants.
    f=np.zeros(18,np.float32)
    for p in frames[t,:3]:
        if p:f[(p-1)%12]=1
    f[12]=(t%16)/16;f[13]=(t%4)/4;f[14]=.5;f[15]=(t//16%4)/3
    f[16]=(t%64)/63;f[17]=.25
    return torch.tensor(f).view(1,1,-1)
def pc_dist(p,q):
    d=(p-q)%12
    return min(d,12-d)
def penalty(p,others,strength):
    if not p:return 0.
    c=0.
    for q in others:
        if not q:continue
        interval=pc_dist(p,q)
        if interval==1:c+=1.4 if strength else .55
        elif interval==2:c+=.6 if strength else .20
        elif interval==6:c+=.5 if strength else .20
    return c
def choose(logits,old,age,t,others,rng,kind,guide=None,motif=None,end=None):
    scores=logits.detach().clone().float();strong=t%4==0
    # Model outputs MIDI+1, 0 rest. The range is a fixed experimental
    # tessitura, not inferred instrumentation.
    lo,hi=(55,84) if kind=="lead" else (48,79)
    for p in range(CLASSES):
        if p and not lo<=p-1<=hi:scores[p]=-torch.inf;continue
        if p==0:
            if kind=="lead":scores[p]-=1.5
            elif old==0 and age>=12:scores[p]-=1.3
        else:
            scores[p]-=penalty(p,others,strong)
            if old and p!=old:scores[p]-=.15*max(0,abs(p-old)-4)+.24*max(0,abs(p-old)-9)
            if kind=="counter" and guide:
                if (p-guide)%12==0:scores[p]-=1.25
                if p>=guide:scores[p]-=.35
                if abs(p-guide)<=1:scores[p]-=.65
            if motif:scores[p]-=.40*abs(p-motif)
            if end and t%64>=56:scores[p]-=.10*abs(p-end)
        if p!=old and age<2 and t%16!=0:scores[p]-=2.0
        if p!=old and age<4 and t%4!=0:scores[p]-=.55
        if p==old and age>=12:scores[p]-=.10*(age-10)
    v,idx=scores.topk(10)
    return int(idx[torch.multinomial((v/.85).softmax(0),1,generator=rng)])
@torch.inference_mode()
def generate(model,frames,attacks,style,seed,joint):
    rng=torch.Generator().manual_seed(seed)
    y=np.zeros((N,2),dtype=np.int64);old=np.zeros(2,dtype=int);age=np.full(2,4)
    hidden=None;sty=torch.tensor([style])
    # Preserve exact original lead at phrase-closing held notes, and its
    # initial pitch. Joint variant uses a soft recurrence of its own first bar.
    fixed=set()
    for a,b in ((0,32),(32,64),(64,96),(96,128)):
        hits=np.flatnonzero(attacks[a:b,3])
        if len(hits):fixed.update(range(a+int(hits[-1]),b))
    fixed.add(0)
    shift=None
    for t in range(N):
        prev=torch.tensor(old.copy(),dtype=torch.long).view(1,1,2);ctx=context(frames,t)
        # The lead head is independent of the current lead token; counter
        # uses the sampled/forced lead from the same recurrent state.
        logits,_,hidden=model(prev,ctx,sty,prev[:,:,0],hidden)
        accompaniment=frames[t,:3].tolist()
        if not joint or t in fixed:lead=int(frames[t,3])
        else:
            motif=None
            if 64<=t<80 and y[t-64,0] and shift is not None:motif=int(y[t-64,0])+shift
            lead=choose(logits[0,0],int(old[0]),int(age[0]),t,accompaniment,rng,"lead",motif=motif,end=int(frames[(t//64+1)*64-1,3]))
        if t==64 and lead and y[0,0]:shift=lead-int(y[0,0])
        h=hidden[-1].view(1,1,-1)
        co=model.counter(torch.cat([h,model.pitch(torch.tensor([[lead]]))],-1))[0,0]
        counter=choose(co,int(old[1]),int(age[1]),t,accompaniment+[lead],rng,"counter",guide=lead,end=int(frames[(t//64+1)*64-1,1]))
        # A clear shared cadence: release the added line after the last
        # original soprano attack. No forced extra note at the close.
        if t>=max(fixed.intersection(range(96,128))) and t==N-1:counter=0
        y[t]=[lead,counter];age=np.where(y[t]==old,age+1,1);old=y[t].copy()
    return y
def events(x):
    a=0
    while a<len(x):
        b=a+1
        while b<len(x) and x[b]==x[a]:b+=1
        if x[a]:yield a,b,int(x[a]-1)
        a=b
def stats(y,base):
    a,b=y.T;both=(a>0)&(b>0)
    ca=np.r_[True,a[1:]!=a[:-1]]&(a>0);cb=np.r_[True,b[1:]!=b[:-1]]&(b>0)
    ev=list(events(b))
    strong=np.arange(N)%4==0
    return dict(lead_notes=len(list(events(a))),counter_notes=len(ev),
                counter_coverage=float(np.mean(b>0)),joint_coverage=float(np.mean(both)),
                non_octave_fraction=float(np.mean((a[both]-b[both])%12!=0)) if both.any() else 0.,
                asynchronous_onsets=float(np.sum(ca^cb)/max(1,np.sum(ca|cb))),
                counter_large_leaps=sum(abs(v[2]-u[2])>9 for u,v in zip(ev,ev[1:])),
                strong_clash_fraction=float(np.mean([penalty(int(b[t]),base[t,:3].tolist()+[int(a[t])],True)>1.0 for t in np.flatnonzero(strong&(b>0))])) if np.any(strong&(b>0)) else 0.,
                lead_pitch_change_fraction=float(np.mean(a!=base[:,3])))
def score(s):
    # Ranking proxy, not perceptual evaluation. Keep enough moving
    # counter-notes without selecting purely on absence of dissonance.
    return (2*s["non_octave_fraction"]+s["asynchronous_onsets"]
            -2*s["strong_clash_fraction"]-.10*s["counter_large_leaps"]
            -.06*abs(s["counter_notes"]-22)-1.2*abs(s["counter_coverage"]-.8))
def select(model,frames,attacks,style,seed,joint):
    best=None
    for i in range(12):
        y=generate(model,frames,attacks,style,seed+i*137,joint)
        s=stats(y,frames)
        if s["counter_notes"]<5 or s["joint_coverage"]<.25 or s["non_octave_fraction"]<.45:continue
        if joint and (s["lead_notes"]<8 or s["lead_pitch_change_fraction"]<.10):continue
        q=score(s)
        if best is None or q>best[0]:best=(q,y,s,seed+i*137)
    if best is None:raise ValueError("no nontrivial conditional line")
    return best[1:]
def add_line(midi,values,program,name,velocity):
    i=pm.Instrument(program,name=name)
    for a,b,p in events(values):
        i.notes.append(pm.Note(velocity,p,a*STEP,(b-.02)*STEP))
    midi.instruments.append(i)
def render(parts,y,kind,ident,out):
    midi=pm.PrettyMIDI(initial_tempo=96);midi.time_signature_changes=[pm.TimeSignature(4,4,0)]
    # Same instruments and velocities for every comparison. Keep all
    # original accompaniment note events, change only the lead when requested.
    for j,(p,program) in enumerate(zip(parts,(42,48,48,73))):
        if j==3 and kind=="joint":continue
        inst=copy.deepcopy(p);inst.program=program
        for n in inst.notes:n.velocity=(64,53,53,84)[j]
        midi.instruments.append(inst)
    if kind=="joint":add_line(midi,y[:,0],73,"Generated lead",84)
    if kind!="baseline":add_line(midi,y[:,1],68,"Independent counterline",69)
    m=out/"midi"/(ident+".mid");w=out/(ident+".wav");a=out/"audio"/(ident+".mp3")
    midi.write(str(m))
    # Verify all original accompaniment notes survive MIDI serialization.
    check=pm.PrettyMIDI(str(m))
    if len(check.instruments)!=(4 if kind=="baseline" else 5):raise ValueError("part count mismatch")
    for j in range(3):
        old=sorted((n.pitch,round(n.start/STEP),round(n.end/STEP)) for n in parts[j].notes)
        new=sorted((n.pitch,round(n.start/STEP),round(n.end/STEP)) for n in check.instruments[j].notes)
        if old!=new:raise ValueError("accompaniment changed")
    if kind!="joint" and not np.array_equal(raster(parts[3])[0],raster(check.instruments[3])[0]):raise ValueError("lead changed")
    subprocess.run(["fluidsynth","-ni","-R","0","-C","0","-g","0.6","-r","44100","-F",str(w),str(SF),str(m)],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(w),"-af","apad,loudnorm=I=-18:TP=-1.5:LRA=11","-t",str(N*STEP+.35),"-c:a","libmp3lame","-b:a","160k",str(a)],check=True)
    w.unlink()
    dur=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(a)],text=True))
    if abs(dur-N*STEP)>.8:raise ValueError("audio duration mismatch")
    return dict(id=ident,genre=ident,audio="audio/"+a.name,midi="midi/"+m.name,duration=dur)
def self_test(model):
    f=np.tile([49,56,61,65],(N,1));a=np.zeros_like(f,dtype=bool);a[::8]=True
    y=generate(model,f,a,1,22,False)
    assert np.array_equal(y[:,0],f[:,3])
    assert y.shape==(N,2) and y.min()>=0 and y.max()<CLASSES
    assert all(b>a for a,b,_ in events(y[:,1]))
    print("PASS: conditional generation, fixed lead and note timing",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--lines",type=Path,required=True);ap.add_argument("--historical",type=Path,required=True);ap.add_argument("--out",type=Path,default=Path("counterline-audition"));a=ap.parse_args()
    torch.set_num_threads(2)
    ck=torch.load(a.lines/"lines.pt",map_location="cpu",weights_only=False)
    assert ck["styles"]==["beethoven5-8","beethoven9","tchaikovsky6"] and ck["res"]==RES
    model=Lines();model.load_state_dict(ck["state"]);model.eval();self_test(model)
    if not SF.is_file():raise ValueError("soundfont absent: "+str(SF))
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    tracks=[]
    for group in range(1,4):
        for label,style,source in STYLES:
            parts,f,attacks=load_base(a.historical/"midi"/f"group{group:02d}_{source}.mid")
            base=np.stack([f[:,3],np.zeros(N,dtype=int)],1)
            variants=[("baseline",base,None,0)]
            for joint in (False,True):
                y,s,seed=select(model,f,attacks,style,20261216+group*1000+style*100,joint)
                variants.append(("joint" if joint else "counterline",y,s,seed))
            for kind,y,s,seed in variants:
                ident=f"group{group:02d}_{label}_{kind}"
                row=render(parts,y,kind,ident,a.out)
                row.update(model=label+"/"+kind,seed=seed,pair=f"{group}:{label}",line_metrics=s)
                tracks.append(row);print("VALID",ident,json.dumps(s),flush=True)
    assert len(tracks)==27
    payload=dict(version=1,batch="symphony-lines-14",tracks=tracks,source="Trial 12 generated MIDI + Trial 13 learned conditional line model",research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    html=html.replace('["groove","グルーヴ感"]','["counterline","対旋律の魅力"]').replace('["genre","ジャンルらしさ"]','["interaction","旋律間の会話"]').replace('["arrangement","伴奏・編曲"]','["form","楽節のまとまり"]')
    (a.out/"index.html").write_text(html,encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research only. Trial 12 DCML CC BY-NC-SA annotated corpus, Trial 13 S3 and Hauptstimme. Check rights before independent distribution.\n")
    print("PASS: 27 matched listening tracks",flush=True)
if __name__=="__main__":main()
