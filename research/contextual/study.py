#!/usr/bin/env python3
"""Learn contextual multi-voice continuation from contiguous real phrases.

The unsuccessful forced ascending sequence experiment is intentionally not
a prerequisite. Keep the accepted cumulative generator and all ancestors.
"""
import argparse,copy,importlib.util,json,random,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import pretty_midi as pm
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("cumulative_parent",ROOT/"research/cumulative/study.py")
cu=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cu;spec.loader.exec_module(cu)
rf=cu.rf;tm=cu.tm;co=cu.co;na=cu.na;sd=cu.sd;met=cu.met;rec=cu.rec
from lines import s3_checkout

def controls(o,chroma,keys,cuts):
    n=len(o);f=np.zeros((n,33),np.float32)
    f[:,:4]=o;f[:,4:16]=chroma
    for t,(root,minor) in enumerate(keys):
        f[t,16+root]=1;f[t,28]=minor
    for a,b in zip(cuts,cuts[1:]):
        t=np.arange(a,b);f[a:b,29]=(t%16)/16
        f[a:b,30]=(t-a)/max(1,b-a-1)
        f[a:b,31]=(b-1-t)/max(1,b-a-1)
        f[a:b,32]=t/max(1,n-1)
    return f

def examples(works):
    items=[]
    for name,mid,mode,ps in works:
        if mid!=0:continue
        for i in range(len(ps)-2):
            block=ps[i:i+3]
            if any(a["start"]+len(a["x"])!=b["start"] for a,b in zip(block,block[1:])):continue
            x=np.concatenate([p["x"] for p in block])+1
            o=np.concatenate([p["o"] for p in block]).copy();o[0]=True
            if not 24<=len(x)<=256:continue
            cuts=[0]+np.cumsum([len(p["o"]) for p in block]).tolist()
            items.append((name,x,o,cuts,mode))
    return items

class Continuation(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(129,16)
        self.enc=nn.GRU(64+33,96,batch_first=True)
        self.pitch=nn.Linear(96,4*129)
        self.motion=nn.Linear(96,4*49)
        # A separate recurrent trace tracks relative motion across voices.
        # Index 49 marks silence or re-entry, distinct from a held pitch.
        self.interval=nn.Embedding(50,8)
        self.trace=nn.GRU(4*8+4,48,batch_first=True)
        self.recall=nn.Linear(48,96)
        self.gate=nn.Linear(96+4,96)

    def forward(self,x,f,h=None):
        # x[t] is the preceding sonority. Pair its completed movement
        # with its own attack mask, including across streaming calls.
        if h is None:
            enc_h=trace_h=None
            last=torch.zeros_like(x[:,:1])
            attacks=torch.zeros_like(f[:,:1,:4])
        else:
            enc_h,trace_h,last,attacks=h
        before=torch.cat([last,x[:,:-1]],1)
        onset=torch.cat([attacks,f[:,:-1,:4]],1)
        delta=(x-before).clamp(-24,24)+24
        delta=delta.masked_fill((before==0)|(x==0),49)
        motion=torch.cat([self.interval(delta).flatten(-2),onset],-1)
        trace,trace_h=self.trace(motion,trace_h)
        h,enc_h=self.enc(torch.cat([self.emb(x).flatten(-2),f],-1),enc_h)
        # Learn when to reuse the joint contour as the phrase unfolds
        # and approaches its close. Both prediction heads see the result.
        gate=torch.sigmoid(self.gate(torch.cat([h,f[...,29:33]],-1)))
        h=h+gate*torch.tanh(self.recall(trace))
        next_h=(enc_h,trace_h,x[:,-1:],f[:,-1:,:4])
        return self.pitch(h).reshape(*h.shape[:2],4,129),self.motion(h).reshape(*h.shape[:2],4,49),next_h

def batches(rows,seed,train):
    rng=np.random.default_rng(seed);ids=np.arange(len(rows))
    if train:rng.shuffle(ids)
    for s in range(0,len(ids),20):
        g=[rows[int(i)] for i in ids[s:s+20]];n=max(len(x) for _,x,_,_,_ in g)
        X=np.zeros((len(g),n,4),np.int64);Y=np.zeros_like(X);H=np.zeros((len(g),n,33),np.float32);M=np.zeros_like(X,dtype=bool)
        for i,(_,x,o,cuts,mode) in enumerate(g):
            k=int(rng.integers(-5,7)) if train else 0
            x=np.where(x>0,np.clip(x+k,1,128),x);m=len(x)
            # Harmonic skeleton is pitch class only, not a future voicing.
            # Use actual beat sonorities as a supervised proxy for planned
            # harmony; inference uses the historical planner instead.
            c=np.zeros((m,12),np.float32)
            for t in range(0,m,4):
                for v in x[t]:
                    if v:c[t:min(m,t+4),(v-1)%12]=1
            H[i,:m]=controls(o,c,[(k%12,mode)]*m,cuts)
            X[i,1:m]=x[:-1];Y[i,:m]=x;M[i,:m]=o
            # Exclude the first sonority from continuation evaluation.
            M[i,0]=False
        yield tuple(torch.from_numpy(a) for a in (X,H,Y,M))

def epoch(net,rows,seed,opt=None):
    net.train(opt is not None);tot=np.zeros(5)
    for x,f,y,m in batches(rows,seed,opt is not None):
        with torch.set_grad_enabled(opt is not None):
            p,d,_=net(x,f);delta=(y-x).clamp(-24,24)+24
            loss=F.cross_entropy(p[m],y[m])+.45*F.cross_entropy(d[m],delta[m])
            if opt is not None:
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        n=int(m.sum());tot += [float(loss.detach())*n,n,int((p.argmax(-1)[m]==y[m]).sum()),int((x[m]==y[m]).sum()),int((d.argmax(-1)[m]==delta[m]).sum())]
    return dict(loss=float(tot[0]/max(1,tot[1])),pitch_accuracy=float(tot[2]/max(1,tot[1])),hold_baseline=float(tot[3]/max(1,tot[1])),interval_accuracy=float(tot[4]/max(1,tot[1])),events=int(tot[1]))

def train(model,out):
    tr=examples(model.train);va=examples(model.valid);assert tr and va
    net=Continuation();opt=torch.optim.AdamW(net.parameters(),lr=.0015);hist=[];best=float("inf");ck=None
    for i in range(12):
        a=epoch(net,tr,7731+i,opt);b=epoch(net,va,8817)
        row=dict(epoch=i+1,train=a,validation=b);hist.append(row);print("CONTINUATION TRAIN",json.dumps(row),flush=True)
        if b["loss"]<best:best=b["loss"];ck=copy.deepcopy(net.state_dict())
    net.load_state_dict(ck);net.eval();net.requires_grad_(False)
    torch.save(dict(state=ck),out/"continuation.pt")
    (out/"continuation-training.json").write_text(json.dumps(dict(train_blocks=len(tr),validation_blocks=len(va),history=hist),indent=2))
    return net

def controls_for(r):
    n=len(r["o"]);cuts=[0]+np.cumsum([len(p["o"]) for p in r["plan"]]).tolist()
    keys=[tm.scale(k) for k in tm.tonal_context(r["history"],n)]
    return controls(r["o"],cu.chord_features(r["history"],0,n),keys,cuts)

class ContextualMusic(cu.CumulativeMusic):
    def __init__(self,a,arcs,root):
        super().__init__(a,arcs,root)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7731);self.continuation=train(self,a.out)
    def compose(self,request):
        old=super().compose(request);base=old["cumulative"];seed=request["historical_seed"]+21101
        plan=copy.deepcopy(old["plan"]);hp=old["history"];cp=old["cadence"];n=len(base.x)
        cuts=[0]+np.cumsum([len(p["o"]) for p in plan]).tolist()
        start=max(old["opening_ticks"],128)
        r=dict(old,plan=plan,history=hp,cadence=cp,o=base.o[:,:4].copy())
        assert np.array_equal(r["o"],np.concatenate([p["o"] for p in plan]))
        f=controls_for(r);ft=torch.from_numpy(f)[None]
        keys=tm.tonal_context(hp,n)
        source=next(q for q in self.arcs[request["style"]] if q["work"]==old["source"]["work"] and q["span"]==old["source"]["span"])
        _,bach=self.grammar.sample(seed);arc=sd.adapt(source["arc"],bach)
        intent=self.style_grammar.targets(arc,plan,hp,self.model.states)
        # Keep the actual parent contour as a broad direction, not new
        # prescribed rising pitch anchors. Preserve learned target paths.
        intent["contour"]=.65*intent["contour"]+.35*(base.x[:,:4]-1)
        intent["contour"][:start]=base.x[:start,:4]-1
        links=na.motif_links(na.roles(self.root,source),cuts)
        # Reuse the trained refiner with actual preceding music and the
        # parent continuation as a seed, instead of fabricated sequences.
        refin=np.zeros((n,4,129),np.float32)
        with torch.inference_mode():
            for a in range(start,n,32):
                b=min(n,a+32);ks=[tm.scale(k) for k in keys[a:b]]
                prev=base.x[max(0,a-32):a,:4];po=base.o[max(0,a-32):a,:4]
                z=base.x[a:b,:4].copy();o=base.o[a:b,:4].astype(np.float32).copy()
                z[(b-a)//2:]=129;o[(b-a)//2:]=.5
                xx,ff=rf.features(prev,po,z,o,np.array([k[0] for k in ks]),np.array([k[1] for k in ks]),a%16,cu.chord_features(hp,a,b),0)
                logits,_=self.refiner(torch.from_numpy(xx)[None],torch.from_numpy(ff)[None])
                refin[a:b]=logits[0].log_softmax(-1).numpy()
        self.intent=intent;states=self.model.states;pool=[];calls=[]
        # Sample several coherent whole continuations. The recurrent
        # predictor sees actual chosen notes every tick, even during holds.
        for i in range(6):
            original_context=self.model.context;original_scores=self.model.scores
            at=[-1];h=[None];prediction=[None];hits=[0,0]
            def context(*args,**kw):
                at[0]+=1;t=at[0]
                previous=args[0]+1
                p,d,h[0]=self.continuation(previous,ft[:,t:t+1],h[0])
                prediction[0]=(p[0,0].log_softmax(-1),d[0,0].log_softmax(-1))
                return original_context(*args,**kw)
            def scores(z,prev,mask,initial):
                v,p=original_scores(z,prev,mask,initial);t=at[0]
                if t<start:
                    ok=(states==torch.as_tensor(base.x[t,:4]-1)).all(1);assert ok.any()
                    v=v.masked_fill(~ok[None],-torch.inf)
                else:
                    pr,dr=prediction[0];root,minor=tm.scale(keys[t]);phase=0 if t%16==0 else 1 if t%4==0 else 2
                    for j in range(4):
                        if not int(mask[0])&(1<<j):continue
                        pitch=states[:,j]+1;delta=(states[:,j]-prev[0,j]).clamp(-24,24)+24
                        # Soft learned conditional preference; no mandated
                        # transposition, compression, or ascending register.
                        v=v+(.65*pr[j,pitch]+.40*dr[j,delta]+.35*torch.from_numpy(refin[t,j])[pitch])[None]
                        if prev[0,j]>=0:
                            u=(int(prev[0,j])-root)%12;b=(states[:,j]-root).remainder(12)
                            v=v+.45*torch.from_numpy(self.key_motion[int(minor),j,phase,u])[b][None]*(states[:,j]>=0)
                    hits[0]+=1
                hits[1]+=1
                return v,p
            with patch.object(self.model,"context",side_effect=context),patch.object(self.model,"scores",side_effect=scores):
                x,o,k,hits_motif=na.guided_story(self.style_grammar,self.model,self.harm,plan,cp,hp,intent,seed+i*173,links)
            assert at[0]==n-1 and hits[0]>0 and np.array_equal(x[:start]+1,base.x[:start,:4])
            q=self.event_proposal(r,rec.Fragment(x+1,o,()),request["line_seed"]+i*137)
            q.x[:start,4]=base.x[:start,4];q.o[:start,4]=base.o[:start,4]
            if q.x[start,4]!=q.x[start-1,4]:q.o[start,4]=True
            na.validate(r,q);pool.append(q);calls.append(dict(learned_calls=hits[0],all_calls=hits[1],decoder=k,motif=hits_motif))
        f2=met.timeline(n,0,cuts);log=[]
        top=self.build_metric(pool,0,n,pool[0],f2,cuts,log)
        q=max(top,key=lambda z:z.score);self.intent=None
        assert np.array_equal(q.x[:start],base.x[:start]) and np.array_equal(q.o[:start],base.o[:start])
        r.update(contextual=q,reference=base,contextual_contract=na.validate(r,q),contextual_calls=calls,
                 preserved_ticks=start,recursive_nodes=len(log))
        return r

def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical","recursive-time","directed","symphonic","narrative","contrast","tonal","refinement","cumulative"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("contextual-audition"))
    p.add_argument("--data",type=Path,default=Path("contextual-data"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","midi","audio"):(a.out/d).mkdir()
    root=s3_checkout(a.data/"s3");arcs={1:[],2:[]}
    for style,pre in ((1,"be"),(2,"tc")):
        for i in range(1,4):
            work=pre+str(i);arr=sd.load_arcs(root,work)
            if arr:
                f=co.orchestra_profile(root,work)
                for q in arr:q["whole_profile"]=co.sections(f,q["span"]).tolist()
            arcs[style].extend(arr)
    model=ContextualMusic(a,arcs,root)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal","time_tree","refiner","continuation")}
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_previous";row=na.render(r["reference"],ident,a.out)
        assert met.notes(pm.PrettyMIDI(str(a.out/row["midi"])))==met.notes(pm.PrettyMIDI(str(a.cumulative/"midi"/f"group{g:02d}_cumulative.mid")))
        row.update(model="previous",pair=str(g));tracks.append(row)
        q=r["contextual"];ident=f"group{g:02d}_contextual";row=na.render(q,ident,a.out);row.update(model="contextual",pair=str(g));tracks.append(row)
        report=dict(group=g,preserved_ticks=r["preserved_ticks"],calls=r["contextual_calls"],recursive_nodes=r["recursive_nodes"],changed_ticks=(q.x!=r["reference"].x).sum(0).tolist(),contract=r["contextual_contract"],before=co.stats(r["reference"]),after=co.stats(q))
        reports.append(report);print("CONTEXTUAL RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    (a.out/"catalog.json").write_text(json.dumps(dict(version=1,batch="contextual",tracks=tracks,research_only=True),indent=2))
    print("PASS: cumulative parent reproduced, learned continuous joint continuation, unchanged prefix and final cadence",flush=True)
if __name__=="__main__":main()
