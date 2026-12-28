#!/usr/bin/env python3
"""Trial 12: same chorale note decoder, historical harmonic planning.
Research only: CC BY-NC-SA annotated training data. Not a production engine.
"""
import argparse, bisect, copy, json, math, random, re, sys
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
import numpy as np
import torch
from music21 import key, roman
from curriculum import Grammar, FIELDS, STAGES
from form_phrase import (extract,split,signature,PhraseLM,phrase_stats,bar_ticks,density,features,
    METERS,BITS,diagnostics,render,mark_midi,pcset,triad,collision,tonal,Harmony,motion_cost,
    make_plan,cadence_plan,cadence_stats,linked_plans,form_stats,measure,counterpoint_stats)
# Source IDs from manifest are checked at load time, never guessed.
STYLES=(("baroque","bach_en_fr_suites"),("classical","mozart_piano_sonatas"),
        ("beethoven","beethoven_piano_sonatas"),("romantic","chopin_mazurkas"),
        ("tchaikovsky","tchaikovsky_seasons"))
# Support a deliberately restricted DCML roman numeral subset; reject extra
# annotation syntax rather than silently interpreting it as another chord.
RN=r"[#b]*[ivIV]+(?:o|ø|\+)?(?:64|65|43|42|6|7|2)?"
CHORD=re.compile(RN+r"(?:/"+RN+r")?")
LOCAL=("I","i","V","v","IV","iv","ii","iii","vi","bIII","bVI","bVII")
def harmonic_spec(label,local):
    if not CHORD.fullmatch(label) or local not in LOCAL:return None
    try:
        lr=roman.RomanNumeral(local,"C")
        name=lr.root().name
        lk=key.Key(name if local.lstrip("#b")[0].isupper() else name.lower())
        r=roman.RomanNumeral(label,lk)
        pcs=tuple(sorted({p.pitchClass for p in r.pitches}))
        if len(pcs) not in (3,4):return None
        root=r.root().pitchClass
        required=tuple(p for p in pcs if len(pcs)==3 or (p-root)%12!=7)
        return pcs,r.bass().pitchClass,required
    except Exception:return None
def chord_library(vocab,states):
    ss=states.numpy();sound=(ss>=0).all(1)
    ids=np.array([pcset(s) for s in ss]);bass=ss[:,0]%12
    entries=[]
    for ki,local in enumerate(vocab[1]):
        if local not in LOCAL:continue
        for ci,chord in enumerate(vocab[0]):
            spec=harmonic_spec(chord,local)
            if spec is None:continue
            pcs,b,req=spec
            full=sum(1<<p for p in pcs);required=sum(1<<p for p in req)
            # A seventh may omit the perfect fifth, but not the bass or guide tones.
            ok=sound&(bass==b)&((ids==full)|((len(pcs)==4)&(ids==required)))
            if ok.any():
                entries.append(dict(ci=ci,ki=ki,chord=chord,local=local,tones=list(pcs),
                                    mask=torch.from_numpy(ok)))
    if not entries:raise ValueError("no realizable historical chords")
    return entries
class Planner:
    def __init__(self,ck,source,states,library):
        assert tuple(ck["fields"])==FIELDS
        self.vocab=ck["vocab"];self.maps=[{s:i for i,s in enumerate(v)} for v in self.vocab]
        sources=[s["name"] for s in ck["sources"]["sources"]]
        self.sid=sources.index(source)
        self.model=Grammar([len(v) for v in self.vocab],len(sources))
        self.model.load_state_dict(ck["state"]);self.model.eval()
        self.states=states;self.lib=library
    def token(self,values):
        return [m.get(str(v),m.get("none",1)) for m,v in zip(self.maps,values)]
    @torch.inference_mode()
    def plan(self,plan,mid,cp,seed):
        bt=bar_ticks(mid);o=np.concatenate([q["o"] for q in plan]);o[0]=True
        total=len(o);fixed={0:torch.tensor([triad(s)==(0,4) for s in self.states.tolist()])}
        off=0
        for q in plan:
            fixed[off+q["arrival"]]=torch.tensor([triad(s)==q["goal"] for s in self.states.tolist()])
            off+=len(q["o"])
        off=total-len(plan[-1]["o"])
        for t,m in zip(cp["ticks"],cp["masks"]):
            j=off+t;fixed[j]=m & fixed[j] if j in fixed else m
        times=sorted(set(fixed)|{t for t in range(0,total,4) if o[t].all()})
        if not all(o[t].all() for t in times):raise ValueError("history anchor without full attack")
        rng=torch.Generator().manual_seed(seed)
        tokens=[];anchors={};active=[None]*total;prev=None;last_local="I"
        for j,t in enumerate(times):
            end=times[j+1] if j+1<len(times) else total
            d=Fraction(end-t,4)
            allowed=fixed.get(t)
            candidates=[]
            for e in self.lib:
                mask=e["mask"] if allowed is None else e["mask"]&allowed
                if mask.any():candidates.append((e,mask))
            if not candidates:
                if allowed is None:raise ValueError("no free chord")
                # Preserve the original hard cadence even if the vocabulary
                # cannot spell it. Such points are marked unlabelled.
                if not allowed.any():raise ValueError("conflicting hard cadence")
                idx=torch.where(allowed)[0][0];p=self.states[idx]
                chosen=dict(chord="none",local="I",tones=sorted({int(n)%12 for n in p if n>=0}))
                mask=allowed
            else:
                if not tokens:
                    scores=torch.tensor([0. if e["chord"]=="I" and e["local"]=="I" else -12. for e,_ in candidates])
                else:
                    pred=self.model(torch.tensor([tokens]),torch.tensor([self.sid]))
                    ch=pred[0][0,-1].log_softmax(0);lk=pred[1][0,-1].log_softmax(0)
                    scores=torch.stack([ch[e["ci"]]+.8*lk[e["ki"]]-(.45 if e["local"]!=last_local else 0.) for e,_ in candidates])
                    # At planned phrase boundaries keep global tonic/dominant
                    # interpretations when available, avoiding arbitrary relabeling.
                    if allowed is not None:
                        scores-=torch.tensor([0. if e["local"]=="I" else 2. for e,_ in candidates])
                v,ids=scores.topk(min(12,len(scores)))
                i=int(ids[torch.multinomial((v/.75).softmax(0),1,generator=rng)])
                chosen,mask=candidates[i]
            options=self.states[mask]
            if prev is None:
                target=torch.tensor([48,55,60,67])
            else:target=prev
            p=options[(options-target).abs().sum(1).argmin()]
            prev=p;last_local=chosen["local"]
            den=str(min(16,int(round(o[t:end].sum()/max(.25,float(d))))))
            vals=[chosen["chord"],chosen["local"],"0",str(d) if d<=16 else "16+",METERS[mid],
                  str(Fraction(t%bt,16)),"none","none",den,str(int(p[3])%12),
                  str(int(p[3])//12),str(int(p[0])%12),str(min(7,int(p[3]-p[0])//6))]
            tokens.append(self.token(vals))
            anchors[t]=dict(mask=mask,chord=chosen["chord"],local=chosen["local"],tones=chosen["tones"],fixed=allowed is not None)
            for k in range(t,end):active[k]=torch.tensor(chosen["tones"])
        return dict(anchors=anchors,active=active)
def summary(x,plan):
    rows=[]
    for t,a in plan["anchors"].items():
        tones={int(n)%12 for n in x[t] if n>=0}
        rows.append(dict(tick=t,chord=a["chord"],local_key=a["local"],fixed=a["fixed"],
                         actual=x[t].tolist(),in_chord=tones<=set(a["tones"])))
    return dict(anchors=rows,free_anchors=sum(not a["fixed"] for a in rows),
                free_chords=[a["chord"]+"@"+a["local_key"] for a in rows if not a["fixed"]],
                all_in_chord=all(a["in_chord"] for a in rows))
@torch.inference_mode()
def guided(model,harm,plan,mid,mode,seed,counterpoint=False,functional=None,linked=False,history=None):
    model.eval();rng=torch.Generator().manual_seed(seed)
    o=np.concatenate([p["o"] for p in plan]).copy();o[0]=True
    f=np.concatenate([features(p,mid) for p in plan]);f[0,6]=15
    prev=torch.full((1,1,4),-1,dtype=torch.long);pm=torch.zeros(1,1,dtype=torch.long)
    age=torch.zeros(1,1,4,dtype=torch.long);hidden=None;xs=[];offset=0;bt=bar_ticks(mid)
    older=np.full(4,-1); peak=-1; global_center=None
    motif_shift=None; half=4*bt
    for p in plan:
        base=None;phrase_peak=-1;length=len(p["o"])
        reg=p["register"]; lo=torch.tensor(reg["low"]);hi=torch.tensor(reg["high"]);end=torch.tensor(reg["end"])
        final_phrase=offset+length==len(o)
        endpoint=torch.tensor([v==p["goal"] for v in harm.triads],dtype=torch.bool)
        if not endpoint.any():raise ValueError("ending absent from vocabulary")
        for local in range(length):
            t=offset+local;mask=int(o[t]@BITS);m=torch.tensor([mask])
            z,hidden=model.context(prev,pm,age,torch.tensor(f[t:t+1])[None],torch.tensor([mid]),torch.tensor([mode]),hidden)
            if t and not mask:new=prev[0,0]
            else:
                logits,_=model.scores(z[0],prev[0],m,torch.tensor([t==0]))
                logits=logits[0].clone()
                sec=min(3,local*4//length)
                c,ton,cont=p["profile"][sec]
                phase=t%bt;strength=0 if phase==0 else 1 if phase%4==0 else 2
                old=prev[0,0].numpy()
                logits+=harm.prior(mode,strength,sec,pcset(old))
                # Allow tension but penalize excess over the observed coarse
                # phrase contour; stronger penalty at metrical anchors.
                logits-= (.85 if strength<2 else .45)*torch.relu(harm.collision-float(c))
                logits-= .35*(harm.tonal[mode]-float(ton)).abs()
                if base is not None:
                    logits-=.18*(model.states[:,3].float()-base-float(cont)).abs()
                if t:
                    # Avoid prolonged identical dissonant pitch pairs; don't
                    # ban passing tones, suspensions or sevenths categorically.
                    for i in range(4):
                        for j in range(i+1,4):
                            if min(old[i],old[j])<0:continue
                            interval=(int(old[j])-int(old[i]))%12
                            if interval in (1,2,6,10,11) or (i==0 and interval==5):
                                same=(model.states[:,i]==int(old[i]))&(model.states[:,j]==int(old[j]))
                                logits-=.35*same.float()
                if counterpoint:
                    states=model.states.float()
                    # Corpus-derived tessitura. Soft bounds retain room for expressive leaps.
                    logits-=.13*(torch.relu(lo-states)+torch.relu(states-hi)).sum(1)
                    if t:logits-=motion_cost(model.states,old,older)
                    if global_center is not None:
                        logits-=.10*torch.relu(states[:,3]-global_center-7)
                    if local>=length//2:
                        progress=(local-length//2)/max(1,length-length//2)
                        # Gradually target the endpoint register in all voices,
                        # not just the endpoint pitch classes.
                        logits-=progress*.20*(states-end).abs().sum(1)
                        if phrase_peak>=0:
                            logits-=progress*.40*torch.relu(states[:,3]-phrase_peak+1)
                    if local==p["arrival"]:
                        logits-=.38*(states-end).abs().sum(1)
                        if final_phrase:
                            # Prefer a genuine descending or level closing contour,
                            # but allow the ascending leading-tone-to-tonic step.
                            if peak>=0:logits-=.65*torch.relu(states[:,3]-peak+2)
                            if old[3]>=0:
                                ascent=states[:,3]-int(old[3])
                                leading=(int(old[3])%12==11)&(states[:,3].remainder(12)==0)&(ascent==1)
                                logits-=.8*torch.relu(ascent-1)*(~leading).float()
                            # If the previous soprano is a leading tone, reward
                            # its ordinary stepwise resolution, not blind descent.
                            if int(old[3])%12==11:logits+=.8*((states[:,3]-int(old[3]))==1).float()
                if linked:
                    # Recurrence is based on THIS generated opening, not a copied corpus melody.
                    # Reuse its relative intervals; soft scoring allows reharmonization/variation.
                    if half<=t<half+bt:
                        ref=int(xs[t-half][3])
                        if ref>=0:
                            if motif_shift is None:
                                logits-=.45*(model.states[:,3].float()-ref).abs()
                            else:
                                target=ref+motif_shift
                                logits-=1.6*(model.states[:,3].float()-target).abs()
                    # Larger-scale continuity: don't treat every local cadence
                    # as a full stop; bias toward the next group's destination
                    # without replacing the local voice-leading model.
                    if half-bt<=t<half:
                        logits-=.20*(harm.tonal[mode]-float(tonal([43,55,59,62],mode))).abs()
                if functional is not None and final_phrase:
                    ts=functional["ticks"];pc=model.states[:,3].remainder(12)
                    if local in ts:
                        j=ts.index(local)
                        logits[~functional["masks"][j]]=-torch.inf
                        if j and old[3]>=0:
                            logits-=.35*(model.states[:,3]-int(old[3])).abs()
                        # prefer the seventh-to-third register, not just pitch class
                        if j==2 and functional["targets"][1]==5:
                            anchor_pitch=xs[offset+ts[1]][3]
                            logits-=1.0*(model.states[:,3]-(int(anchor_pitch)+functional["third"]-5)).abs()
                    elif ts[0]<=local<ts[-1]:
                        j=1 if local>=ts[1] else 0
                        chord=torch.isin(pc,torch.tensor(functional["tones"][j]))
                        # Treat weak-beat non-chord notes as possible connectors,
                        # not automatically as errors; anchor harmony is a plan.
                        if phase%4==0:logits-=.7*(~chord).float()
                        nxt=next(tn for tn in ts if tn>local)
                        if mask&8:
                            # Look ahead to the next target; near the target
                            # prefer a step or a held common pitch. No mandatory ornament.
                            target=functional["targets"][ts.index(nxt)]
                            dist=(pc-target).remainder(12)
                            dist=torch.minimum(dist,12-dist).float()
                            if not p["o"][local+1:nxt,3].any():
                                logits-=.8*torch.relu(dist-2)
                                if old[3]>=0:
                                    step=(model.states[:,3]-int(old[3])).abs()
                                    logits+=.25*((~chord)&(dist>0)&(dist<=2)&(step<=2)&(step>0)).float()
                if history is not None:
                    if t in history["anchors"]:
                        logits[~history["anchors"][t]["mask"]]=-torch.inf
                    elif history["active"][t] is not None:
                        active=history["active"][t]
                        pc=model.states.remainder(12)
                        outside=(~torch.isin(pc,active))&(model.states>=0)
                        logits-=(.48 if strength<2 else .14)*outside.sum(1)
                if local==p["arrival"]:
                    logits[~endpoint]=-torch.inf
                v,idx=logits.topk(min(12,len(logits)))
                if not torch.isfinite(v[0]):raise ValueError("no legal guided sonority")
                new=model.states[idx[torch.multinomial((v/.9).softmax(0),1,generator=rng)].item()]
            if linked and t==half and new[3]>=0 and xs[0][3]>=0:motif_shift=int(new[3])-int(xs[0][3])
            if base is None and new[3]>=0:base=float(new[3])
            if new[3]>=0:
                phrase_peak=max(phrase_peak,int(new[3]))
                peak=max(peak,int(new[3]))
                if global_center is None:global_center=float(new[3])
            old_pitch=prev[0,0].numpy().copy()
            new_pitch=new.numpy().copy()
            changed=old_pitch!=new_pitch
            older[changed]=old_pitch[changed]
            xs.append(new_pitch);prev=new.view(1,1,4);pm=m.view(1,1)
            age=torch.where(torch.tensor(o[t]).view(1,1,4),torch.zeros_like(age),age+1).clamp_max(64)
        offset+=length
    return np.array(xs),o

def self_test():
    assert harmonic_spec("I","I")[:2]==((0,4,7),0)
    assert harmonic_spec("V7","I")[0]==(2,5,7,11)
    assert harmonic_spec("I","V")[0]==(2,7,11)
    assert harmonic_spec("I(64)","I") is None
    ss=torch.tensor([[48,55,60,64],[43,55,59,65],[43,50,59,65]])
    lib=chord_library([["<PAD>","I","V7"],["I"]],ss)
    assert any(e["chord"]=="V7" and e["mask"].tolist()==[False,True,True] for e in lib)
    print("PASS: Roman numeral conversion, inversions and incomplete seventh voicings",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--history",type=Path,required=True)
    ap.add_argument("--previous",type=Path,required=True);ap.add_argument("--out",type=Path,default=Path("historical-audition"))
    a=ap.parse_args();torch.set_num_threads(4);self_test()
    ck=torch.load(a.previous/"model.pt",map_location="cpu",weights_only=False)
    old=json.loads((a.previous/"training.json").read_text())
    data,_=extract();tr,va=split(data)
    if [w[0] for w in tr]!=old["train_works"] or [w[0] for w in va]!=old["validation_works"]:raise ValueError("split mismatch")
    states=sorted({tuple(z) for _,_,_,ps in tr for p in ps for z in p["x"]})
    if states!=ck["states"]:raise ValueError("vocabulary mismatch")
    model=PhraseLM(states);model.load_state_dict(ck["state"]);model.eval()
    harm=Harmony(tr,states);signatures={signature(p["x"]) for _,_,_,ps in data for p in ps}
    planners={}
    # Use the same final selected checkpoint for every source, isolating the style
    # embedding rather than comparing different historical checkpoint ages.
    hist=torch.load(a.history/"tchaikovsky.pt",map_location="cpu",weights_only=False)
    library=chord_library(hist["vocab"],model.states)
    print("LIBRARY",len(library),flush=True)
    for style,source in STYLES:planners[style]=Planner(hist,source,model.states,library)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    tracks=[];reject=[];mid=0;mode=0
    for group in range(3):
        for attempt in range(24):
            seed=20261216+group*100+attempt
            try:
                _,plan=linked_plans(make_plan(tr,mid,mode,seed),mid)
                # Avoid accidental Picardy/minor mismatch in this fixed C-major comparison.
                if plan[-1]["goal"]!=(0,4):raise ValueError("not major tonic")
                cp=cadence_plan(plan,mode,model.states)
                variants=[]
                for style in ("baseline",)+tuple(planners):
                    hp=None if style=="baseline" else planners[style].plan(plan,mid,cp,seed+17)
                    if hp and sum(not e["fixed"] for e in hp["anchors"].values())<3:raise ValueError("too few free anchors")
                    x,o=guided(model,harm,plan,mid,mode,seed,True,cp,True,hp)
                    d=diagnostics(x,o,mid)
                    if d["soprano_notes"]<8 or d["distinct_sonorities"]<5 or np.any(x[:,3]<0):raise ValueError("static or silent lead")
                    off=0
                    for q in plan:
                        n=len(q["o"])
                        if signature(x[off:off+n]) in signatures:raise ValueError("exact source melody phrase")
                        off+=n
                    cs=cadence_stats(x,o,plan,cp);fs=form_stats(x,o,mid)
                    if not(cs["all_chords"] and cs["all_targets"] and fs["question_answer"]):raise ValueError("baseline form regression")
                    hs=summary(x,hp) if hp else None
                    if hp and not hs["all_in_chord"]:raise ValueError("historical anchor mismatch")
                    variants.append((style,x,o,cs,fs,hs))
                # Only render complete matched groups.
                for style,x,o,cs,fs,hs in variants:
                    ident=f"group{group+1:02d}_{style}"
                    row=render(x,o,mid,ident,a.out);mark_midi(a.out/row["midi"],mid,2)
                    row.update(model="Historical/"+style,genre=style+" / 4/4",seed=seed,pair=str(group+1),
                               cadence=cs,form=fs,harmony=hs,counterpoint=counterpoint_stats(x))
                    tracks.append(row)
                    print("VALID",group+1,style,json.dumps(hs),flush=True)
                break
            except (ValueError,RuntimeError) as e:
                reject.append(dict(group=group+1,seed=seed,error=str(e)));print("REJECT",group+1,seed,str(e),flush=True)
        else:raise RuntimeError("no complete matched group "+str(group+1))
    payload=dict(version=1,batch="historical-12",tracks=tracks,rejected=reject,source="Research-only DCML harmonic model + Trial 10 note decoder")
    (a.out/"catalog.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8")
    html=html.replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    (a.out/"NOTICE.txt").write_text("Research-only comparison; CC BY-NC-SA annotated data. No claim of reproducing composers' complete style. See research/history/README.md.\n")
    print("PASS: matched historical audition",len(tracks),"tracks",flush=True)
if __name__=="__main__":main()
