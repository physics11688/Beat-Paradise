#!/usr/bin/env python3
"""Directed generative phrase development on the inherited recursive engine.

Learn multi-phrase trajectories and event-to-event approaches from actual
training works. New plans and note proposals are produced BEFORE recursive
assembly. This is not another stand-alone output discriminator.
"""
import argparse, copy, importlib.util, json, random, shutil, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("recursive_time_parent",ROOT/"research/recursive_time/study.py")
rt=importlib.util.module_from_spec(spec);sys.modules[spec.name]=rt;spec.loader.exec_module(rt)
met=rt.met;rec=rt.rec
from form_phrase import make_plan,linked_plans,cadence_plan,profile,register_profile,density,collision,tonal
from phrase_lm import signature
from meter_lm import diagnostics

def describe(x,o):
    # Actual voice trajectories, attack density and harmonic tension
    # aggregated to phrase-relative sections, not source note sequences.
    centers=[];dens=[];tension=[]
    for a in np.array_split(np.arange(len(x)),8):
        centers.append([float(np.mean(x[a,j][x[a,j]>=0])) if np.any(x[a,j]>=0) else 60. for j in range(4)])
        dens.append(float(o[a].mean()))
        tension.append([float(np.mean([collision(s) for s in x[a]])),float(np.mean([tonal(s,0) for s in x[a]]))])
    return dict(contour=np.array(centers),density=np.array(dens),tension=np.array(tension))
class PhraseGrammar:
    def __init__(self,works):
        self.arcs=[];self.motion=np.ones((4,3,49),np.float64)*.5
        self.approach=np.ones((4,3,49,49),np.float64)*.25
        for name,mid,mode,ps in works:
            if mid!=0 or mode!=0:continue
            for i in range(len(ps)-3):
                q=ps[i:i+4]
                if not all(a["start"]+len(a["x"])==b["start"] for a,b in zip(q,q[1:])):continue
                if not all(len(p["x"])>=8 and np.all(p["x"]>=0) for p in q):continue
                d=[describe(p["x"],p["o"]) for p in q]
                # Shape jointly learned across neighboring phrases, rather
                # than independently choosing four unrelated local arches.
                self.arcs.append((name,d))
            for p in ps:
                x=p["x"];o=p["o"]
                for j in range(4):
                    ev=[(t,int(x[t,j])) for t in range(len(x)) if o[t,j] and x[t,j]>=0]
                    for (ta,a),(tb,b) in zip(ev,ev[1:]):
                        phase=(tb+p["phase"])%16;k=0 if phase==0 else 1 if phase%4==0 else 2
                        self.motion[j,k,np.clip(b-a,-24,24)+24]+=1
                    for (ta,a),(tb,b),(tc,c) in zip(ev,ev[1:],ev[2:]):
                        phase=(tb+p["phase"])%16;k=0 if phase==0 else 1 if phase%4==0 else 2
                        self.approach[j,k,np.clip(b-a,-24,24)+24,np.clip(c-b,-24,24)+24]+=1
        if not self.arcs:raise ValueError("no continuous four-phrase examples")
        self.motion=np.log(self.motion/self.motion.sum(-1,keepdims=True))
        self.approach=np.log(self.approach/self.approach.sum((-1,-2),keepdims=True))
        self.approach-=self.approach.max((-1,-2),keepdims=True)
    def sample(self,seed):
        return random.Random(seed).choice(self.arcs)
    def plan(self,works,states,arc,seed):
        candidates=[]
        for i in range(24):
            try:
                p=make_plan(works,0,0,seed+i*97)
                _,q=linked_plans(p,0)
                # Keep the inherited relationship between phrase goals and
                # relative motif; allow a varied rhythmic return instead of
                # forcing the first bar of phrase 3 to be an exact duplicate.
                q[2]["o"]=p[2]["o"].copy();q[2]["density"]=density(q[2]["o"])
                if q[-1]["goal"]!=(0,4):continue
                cp=cadence_plan(q,0,states)
                cost=0.
                for z,d in zip(q,arc):
                    den=np.array([np.mean(z["o"][a]) for a in np.array_split(np.arange(len(z["o"])),8)])
                    cost+=float(np.mean(np.abs(den-d["density"])))
                    # Transfer observed phrase-specific profiles, not notes.
                    z["profile"]=np.column_stack([d["tension"].reshape(4,2,2).mean(1),
                       (d["contour"][:,3]-d["contour"][0,3]).reshape(4,2).mean(1)])
                candidates.append((cost,q,cp))
            except (ValueError,RuntimeError):continue
        if not candidates:raise ValueError("no cadence-compatible rhythm plan")
        candidates.sort(key=lambda z:z[0])
        _,q,cp=random.Random(seed+31).choice(candidates[:min(4,len(candidates))])
        return q,cp
    def targets(self,arc,plan,hp,states):
        # Parent/child goal path: use observed four-phrase contour as a
        # shared intent. Select mutually realizable target sonorities with
        # dynamic programming across all planned harmonic anchors.
        desired=np.concatenate([np.stack([np.interp(np.arange(len(p["o"])),
                           np.linspace(0,len(p["o"])-1,8),d["contour"][:,j])
                           for j in range(4)],1) for p,d in zip(plan,arc)])
        ts=sorted(hp["anchors"]);ss=states.numpy();choices=[];costs=[]
        for t in ts:
            opts=ss[hp["anchors"][t]["mask"].numpy()]
            if not len(opts):raise ValueError("empty harmonic anchor")
            cost=np.mean(np.abs(opts-desired[t]),1)
            idx=np.argsort(cost)[:min(28,len(cost))]
            choices.append(opts[idx]);costs.append(cost[idx])
        dp=-costs[0]*.40;back=[]
        for k in range(1,len(ts)):
            a,b=choices[k-1],choices[k];t=ts[k]
            phase=0 if t%16==0 else 1 if t%4==0 else 2
            move=np.clip(b[None,:,:]-a[:,None,:],-24,24)+24
            rel=sum(self.motion[j,phase,move[:,:,j]] for j in range(4))/4
            v=dp[:,None]+.65*rel-.40*costs[k][None,:]
            back.append(v.argmax(0));dp=v.max(0)
        idx=int(dp.argmax());path=[choices[-1][idx]]
        for k in range(len(back)-1,-1,-1):
            idx=int(back[k][idx]);path.append(choices[k][idx])
        targets=np.array(path[::-1],np.int64)
        # A continuous goal curve between structural target notes; all
        # four voices have their own path, anchored to the same harmony.
        route=np.stack([np.interp(np.arange(len(desired)),ts,targets[:,j]) for j in range(4)],1)
        contour=.6*route+.4*desired
        return dict(ticks=ts,targets=targets,contour=contour,desired=desired)
    def guide(self,model,harm,plan,cp,hp,intent,seed):
        # This extends the actual inherited joint decoder; its learned
        # sonority, metric, voice-leading, tension, motif, target-note and
        # functional-cadence code all run unchanged.
        orig_context=model.context;orig_scores=model.scores
        at=[-1];calls=[0];states=model.states;ts=intent["ticks"]
        attack=np.concatenate([p["o"] for p in plan]);n=len(attack)
        next_attack=np.full((n,4),n,int)
        for j in range(4):
            nxt=n
            for t in range(n-1,-1,-1):
                next_attack[t,j]=nxt
                if attack[t,j]:nxt=t
        goals={t:p for t,p in zip(ts,intent["targets"])}
        def context(*args,**kw):
            at[0]+=1;return orig_context(*args,**kw)
        def scores(h,prev,mask,initial):
            z,p=orig_scores(h,prev,mask,initial);t=at[0];calls[0]+=1
            assert 0<=t<n
            phase=0 if t%16==0 else 1 if t%4==0 else 2
            current=prev[0].cpu().numpy()
            goal=torch.as_tensor(intent["contour"][t],dtype=torch.float32)
            sound=(states>=0)
            moving=torch.tensor([(int(mask[0])>>j)&1 for j in range(4)],dtype=torch.bool)
            # Soft trajectory and destination conditioning, not a new
            # post-hoc ranking gate. Do not move held voices.
            cost=((states-goal).abs()*sound*moving).sum(1)
            z=z-.22*cost[None]
            if t in goals:
                d=(states-torch.as_tensor(goals[t])).abs().sum(1)
                z=z-.65*d[None]
            else:
                # Empirical two-interval approach likelihood when the
                # voice's next actual attack is a harmonic target.
                for j in range(4):
                    nxt=int(next_attack[t,j])
                    if not moving[j] or current[j]<0 or nxt not in goals:continue
                    a=(states[:,j]-int(current[j])).clamp(-24,24)+24
                    b=(int(goals[nxt][j])-states[:,j]).clamp(-24,24)+24
                    q=torch.from_numpy(self.approach[j,phase]).float()[a,b]
                    z=z+.35*(q*(states[:,j]>=0))[None]
            return z,p
        with patch.object(model,"context",side_effect=context),patch.object(model,"scores",side_effect=scores):
            x,o=rec.historical.guided(model,harm,plan,0,0,seed,True,cp,True,hp)
        assert at[0]==n-1 and calls[0]>0
        return x,o,calls[0]
class DirectedDevelopmentMusic(rt.RecursiveTimeMusic):
    def __init__(self,a):
        super().__init__(a)
        ck=torch.load(a.recursive_time/"recursive_time.pt",map_location="cpu",weights_only=False)
        missing,extra=self.time_tree.load_state_dict(ck["state"],strict=False)
        assert not extra and all(k.startswith(("old_tree.","old_temporal.")) for k in missing)
        self.time_tree.eval();self.time_tree.requires_grad_(False)
        self.grammar=PhraseGrammar(self.train);self.intent=None
    @torch.inference_mode()
    def rank(self,items,a,b,base,f,width=4):
        if self.intent is None:return super().rank(items,a,b,base,f,width)
        # All prior harmonic, metrical, recursive child and overlap scores
        # remain active. Compare to this specific node's musical destination.
        qs=super().rank(items,a,b,base,f,width=len(items))
        route=self.intent["contour"][a:b]
        for q in qs:
            d=np.abs(q.x[:,:4]-1-route);mask=q.x[:,:4]>0
            q.score-=.25*float(d[mask].mean() if mask.any() else 12)
            for t,p in zip(self.intent["ticks"],self.intent["targets"]):
                if a<=t<b:q.score-=.35*float(np.abs(q.x[t-a,:4]-1-p).mean())
        return sorted(qs,key=lambda q:q.score,reverse=True)[:width]
    def compose(self,request):
        self.intent=None
        old=super().compose(request)
        # Construct a NEW rhythm, harmonic route and target path from
        # learned adjacent-phrase relations. Keep the old score as an
        # audition control, not as the only admissible solution.
        seed=request["historical_seed"]+701
        ref,arc=self.grammar.sample(seed)
        plan,cp=self.grammar.plan(self.train,self.model.states,arc,seed)
        hp=self.planners[request["source"]].plan(plan,0,cp,seed+17)
        intent=self.grammar.targets(arc,plan,hp,self.model.states)
        planned_attacks=np.concatenate([p["o"] for p in plan]).copy()
        planned_attacks[0]=True
        # The inherited validator checks r["o"], so bind it to the newly
        # generated plan, not the previous audition\'s rhythm mask.
        r=dict(old,plan=plan,cadence=cp,history=hp,mid=0,mode=0,o=planned_attacks)
        self.intent=intent;pool=[];calls=[]
        for i in range(5):
            x,o,n=self.grammar.guide(self.model,self.harm,plan,cp,hp,intent,seed+i*173)
            assert np.array_equal(o,planned_attacks), "decoder departed from new rhythm plan"
            q=self.proposal(r,x,o,request["line_seed"]+i*137)
            rec.assert_parent_contract(r,q.x,q.o)
            pool.append(q);calls.append(n)
        pool += [self.event_proposal(r,q,request["line_seed"]+501+i*137) for i,q in enumerate(pool[:3])]
        cuts=[0]+np.cumsum([len(p["o"]) for p in plan]).tolist()
        f=met.timeline(len(pool[0].x),0,cuts);log=[]
        top=self.build_metric(pool,0,len(pool[0].x),pool[0],f,cuts,log)
        q=max(top,key=lambda z:z.score)
        self.intent=None
        contract=rec.assert_parent_contract(r,q.x,q.o)
        r.update(directed=q,previous=old["metric"],intent=intent,contract=contract,
                 intent_source=ref,generation_calls=calls,node_log=log,old_plan=old["plan"])
        return r
def metrics(q,r):
    x=q.x[:,:4]-1;o=q.o[:,:4];it=r["intent"];counts=[]
    for j in range(4):
        ev=[(t,int(x[t,j])) for t in range(len(x)) if o[t,j] and x[t,j]>=0]
        pc=0;approach=0
        for (ta,a),(tb,b),(tc,c) in zip(ev,ev[1:],ev[2:]):
            if 0<abs(b-a)<=2 and 0<abs(c-b)<=2 and (b-a)*(c-b)>0:pc+=1
            if tc in it["ticks"] and 0<abs(c-b)<=2:approach+=1
        counts.append(dict(stepwise_triples=pc,target_step_approaches=approach))
    return dict(target_mean_absolute_error=float(np.abs(x[it["ticks"]]-it["targets"]).mean()),
      per_voice_approach=counts,phrase_profiles=[dict(density=float(o[a:a+32].mean()),
        ranges=np.ptp(x[a:a+32],axis=0).tolist(),mean_pitch=np.mean(x[a:a+32],axis=0).tolist(),
        collision=float(np.mean([collision(s) for s in x[a:a+32]])),tonal=float(np.mean([tonal(s,0) for s in x[a:a+32]]))) for a in range(0,len(x),32)])
def main():
    p=argparse.ArgumentParser()
    for n in ("phrase","history","historical","lines","accepted","recursive","continuous","metrical","recursive-time"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("directed-development-audition"))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261216)
    a.out.mkdir(parents=True,exist_ok=False)
    for d in ("parent-midi","audio","midi"):(a.out/d).mkdir()
    model=DirectedDevelopmentMusic(a)
    print("LEARNED FOUR PHRASE ARCS",len(model.grammar.arcs),flush=True)
    frozen={n:{k:v.clone() for k,v in getattr(model,n).state_dict().items()} for n in ("model","lines","tree","trajectory","temporal","time_tree")}
    np.savez_compressed(a.out/"learned_phrase_motion.npz",motion=model.grammar.motion,approach=model.grammar.approach)
    hc=json.loads((a.historical/"catalog.json").read_text())["tracks"];ac=json.loads((a.accepted/"catalog.json").read_text())["tracks"]
    tracks=[];reports=[]
    for g,label,style,source in ((1,"beethoven9",1,"beethoven"),(2,"tchaikovsky6",2,"tchaikovsky"),(3,"beethoven9",1,"beethoven")):
        hid=f"group{g:02d}_{source}";aid=f"group{g:02d}_{label}_joint";h=met.lookup(hc,hid);s=met.lookup(ac,aid)
        req=dict(historical_id=hid,accepted_id=aid,historical_seed=int(h["seed"]),line_seed=int(s["seed"]),source=source,style=style)
        r=model.compose(req)
        ident=f"group{g:02d}_previous";old=f"group{g:02d}_recursive_time"
        for d,suffix in (("audio",".mp3"),("midi",".mid")):shutil.copy2(a.recursive_time/d/(old+suffix),a.out/d/(ident+suffix))
        tracks.append(dict(id=ident,genre="previous",model="previous",audio="audio/"+ident+".mp3",midi="midi/"+ident+".mid",pair=str(g)))
        ident=f"group{g:02d}_directed_development"
        row=met.render(r["directed"],ident,a.out);row.update(model="directed_development",pair=str(g));tracks.append(row)
        q=r["directed"];prev=r["previous"]
        report=dict(group=g,source_arc=r["intent_source"],joint_decoder_guided_calls=r["generation_calls"],
                    changed_pitch_ticks_per_voice=(q.x!=prev.x).sum(0).tolist(),changed_event_ticks_per_voice=(q.o!=prev.o).sum(0).tolist(),
                    targets=[dict(tick=t,pitches=p.tolist()) for t,p in zip(r["intent"]["ticks"],r["intent"]["targets"])],
                    inherited_contract=r["contract"],metrics=metrics(q,r),recursive_nodes=len(r["node_log"]))
        reports.append(report);print("DIRECTED DEVELOPMENT RESULT",json.dumps(report),flush=True)
    for n,state in frozen.items():assert all(torch.equal(v,state[k]) for k,v in getattr(model,n).state_dict().items())
    (a.out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    payload=dict(version=1,batch="directed-development",tracks=tracks,research_only=True)
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2))
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8").replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("PASS: learned multi-phrase intent, actual target-conditioned joint generation, inherited recursive evaluation, six audition tracks",flush=True)
if __name__=="__main__":main()
