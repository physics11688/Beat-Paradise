#!/usr/bin/env python3
"""Relation-aware symbolic language model, experimental catalog-only baseline.
Not a model of human musical pleasure. Never modifies the production catalog.
"""
import argparse, collections, hashlib, json, math, random
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from composer_ai import ROOT, CHANNELS, load_catalog, candidate, validate
from preview_composer import render
from render_audio import midi

REST, HOLD, UNK, BOS = (), (-1,), (-2,), (-3,)
SPECIAL = [REST,HOLD,UNK,BOS]
STEPS = 128
ROLES = 4

def encode(row):
    """One event-set token per sixteenth and role. Note gates approximated by HOLD."""
    total=row["bars"]*16
    grid=[[REST]*ROLES for _ in range(total)]
    for r,ch in enumerate(CHANNELS):
        starts=collections.defaultdict(list)
        for c,t,n,d,v in row["events"]:
            if c!=ch: continue
            a=round(t*4)
            if 0<=a<total:
                starts[a].append((n,max(1,round(d*4))))
        positions=sorted(starts)
        for i,a in enumerate(positions):
            pitches=tuple(sorted({n for n,d in starts[a]}))
            if ch==2: pitches=(max(pitches),)
            grid[a][r]=pitches
            end=min(total,positions[i+1] if i+1<len(positions) else total,
                    a+max(d for n,d in starts[a]))
            if ch!=9:
                for t in range(a+1,end): grid[t][r]=HOLD
    return grid

def vocabulary(sequences):
    return [SPECIAL+sorted({frame[r] for seq in sequences for frame in seq if frame[r] not in SPECIAL})
            for r in range(ROLES)]

def tokenize(seq,voc):
    maps=[{v:i for i,v in enumerate(vs)} for vs in voc]
    return torch.tensor([[maps[r].get(token,2) for r,token in enumerate(frame)] for frame in seq],dtype=torch.long)

def decode(tokens,voc,programs):
    events=[]
    for r,ch in enumerate(CHANNELS):
        active=[]
        for t,frame in enumerate(tokens):
            symbol=voc[r][frame[r]]
            if symbol==HOLD:
                for e in active: e[3]+=.25
                continue
            active=[]
            if symbol in SPECIAL: continue
            for pitch in symbol:
                e=[ch,t/4,pitch,.10 if ch==9 else .25,[78,62,85,75][r]]
                events.append(e)
                if ch!=9: active.append(e)
    return sorted(events,key=lambda e:(e[1],e[0],e[2]))

class RelationLM(nn.Module):
    """Causal time attention, plus ordered same-time role factorization.
    P(frame|past) = product P(role_r | past, earlier roles of frame).
    No access to future frames or ungenerated voices during inference.
    """
    def __init__(self,sizes,genres,width=96):
        super().__init__()
        self.width=width
        self.emb=nn.ModuleList(nn.Embedding(s,width) for s in sizes)
        self.mix=nn.Linear(width*ROLES,width)
        self.genre=nn.Embedding(genres,width)
        self.position=nn.Embedding(STEPS,width)
        self.beat=nn.Embedding(16,width)
        self.phrase=nn.Embedding(4,width)
        layer=nn.TransformerEncoderLayer(width,4,width*2,dropout=.1,batch_first=True,norm_first=True)
        self.temporal=nn.TransformerEncoder(layer,3,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width)
        self.role=nn.Embedding(ROLES,width)
        self.vertical=nn.GRUCell(width,width)
        self.head=nn.ModuleList(nn.Linear(width,s) for s in sizes)

    def context(self,previous,genre):
        B,T,R=previous.shape
        pos=torch.arange(T,device=previous.device)
        x=self.mix(torch.cat([self.emb[r](previous[:,:,r]) for r in range(R)],dim=-1))
        x=x+self.genre(genre)[:,None]+self.position(pos)+self.beat(pos%16)+self.phrase((pos//32)%4)
        mask=torch.ones(T,T,dtype=torch.bool,device=x.device).triu(1)
        return self.norm(self.temporal(x,mask=mask))

    def forward(self,previous,genre,target):
        B,T,R=previous.shape
        h=self.context(previous,genre).reshape(B*T,self.width)
        out=[]
        for r in range(R):
            out.append(self.head[r](h+self.role.weight[r]).reshape(B,T,-1))
            h=self.vertical(self.emb[r](target[:,:,r]).reshape(B*T,self.width),h)
        return out

def shift(x):
    return torch.cat([torch.full_like(x[:,:1],3),x[:,:-1]],dim=1)

def loss(model,x,g):
    logits=model(shift(x),g,x)
    losses=[F.cross_entropy(z.flatten(0,1),x[:,:,r].flatten(),ignore_index=2,reduction="sum")
            for r,z in enumerate(logits)]
    return sum(losses)/(x!=2).sum().clamp_min(1)

def choose(logits,previous,r,mode,step,rng):
    """Use base conditional distribution, not temperature as the surprise control.
    Rank by cumulative probability mass; favor a region within a 97% nucleus.
    Logs report surprisal and entropy of the original valid-token distribution.
    """
    z=logits.detach().clone()
    z[2:4]=-torch.inf
    if previous in (0,2,3) or r==3: z[1]=-torch.inf
    p=z.softmax(-1)
    positive=p>0
    entropy=float(-(p[positive]*p[positive].log2()).sum())
    values,ids=p.sort(descending=True)
    cumulative=values.cumsum(0)
    valid=(cumulative-values<.97)&(values>0)
    weights=values*valid
    # At the response entrance, test a surprising but plausible harmonic/lead event;
    # at the subsequent beat test restoration of expectation. No preference claim.
    phase=step%64
    goal=None
    if mode=="expectation" and r in (1,2):
        if phase in (32,): goal=.78
        elif phase in (36,60): goal=.20
    if goal is not None:
        midpoint=cumulative-values/2
        weights=weights*torch.exp(-((midpoint-goal)/.23)**2)
    k=int(torch.multinomial(weights,1,generator=rng))
    token=int(ids[k])
    return token,dict(entropy_bits=entropy,surprise_bits=-math.log2(float(p[token])),goal=goal)

@torch.inference_mode()
def generate(model,voc,genre,mode,seed):
    model.eval()
    rng=torch.Generator().manual_seed(seed)
    frames=[]
    diagnostics=[]
    for t in range(STEPS):
        past=torch.tensor([[ [3]*ROLES ]+frames],dtype=torch.long)
        h=model.context(past,torch.tensor([genre]))[:,-1]
        frame=[]
        for r in range(ROLES):
            token,info=choose(model.head[r](h+model.role.weight[r])[0],
                              frames[-1][r] if frames else 0,r,mode,t,rng)
            frame.append(token)
            diagnostics.append(dict(step=t,role=r,token=token,**info))
            h=model.vertical(model.emb[r](torch.tensor([token])),h)
        frames.append(frame)
    return frames,diagnostics

def self_test():
    torch.manual_seed(1)
    m=RelationLM([12]*4,2,width=32).eval()
    x=torch.randint(4,12,(2,12,4)); g=torch.zeros(2,dtype=torch.long)
    with torch.no_grad():
        a=m(shift(x),g,x)
        y=x.clone();y[:,7:]=torch.randint(4,12,y[:,7:].shape)
        b=m(shift(y),g,y)
        for r in range(4): torch.testing.assert_close(a[r][:,:7],b[r][:,:7])
        y=x.clone();y[:,5,2:]=torch.randint(4,12,y[:,5,2:].shape)
        b=m(shift(y),g,y)
        for r in range(3): torch.testing.assert_close(a[r][:,5],b[r][:,5])
    assert math.isfinite(float(loss(m,x,g)))
    token,info=choose(torch.tensor([0.,9.,0.,0.,1.]),0,2,"expectation",32,torch.Generator().manual_seed(1))
    assert token in (0,4) and info["goal"]==.78
    print("PASS: no future/role leakage; legal sampling; finite loss")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("relation-audition"))
    p.add_argument("--epochs",type=int,default=24)
    p.add_argument("--seed",type=int,default=20261216)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--genres",nargs="+",default=["pop","jazz","rock","latin","citypop","orchestra"])
    a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(a.seed);random.seed(a.seed)
    self_test()
    if a.self_test:return
    rows,stages=load_catalog()
    corpus=[(r,s,encode(r)) for r,s in zip(rows,stages) if r["bars"]==8 and s.get("genre")]
    # Hold out one title per genre when possible; titles are not independent underlying compositions.
    by=collections.defaultdict(list)
    for item in corpus:by[item[1]["genre"]].append(item)
    genres=sorted(by); train=[]; held=[]
    for g,items in sorted(by.items()):
        items=sorted(items,key=lambda v:hashlib.sha256(v[0]["title"].encode()).hexdigest())
        train.extend(items[1:] if len(items)>1 else items)
        if len(items)>1:held.append(items[0])
    voc=vocabulary([x[2] for x in train])
    def dataset(items):
        return torch.stack([tokenize(x[2],voc) for x in items]),torch.tensor([genres.index(x[1]["genre"]) for x in items])
    x,g=dataset(train); vx,vg=dataset(held)
    model=RelationLM(list(map(len,voc)),len(genres))
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    history=[]
    for epoch in range(a.epochs):
        model.train()
        for ids in torch.randperm(len(x)).split(8):
            opt.zero_grad()
            l=loss(model,x[ids],g[ids]);l.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        model.eval()
        with torch.no_grad():
            record=dict(epoch=epoch+1,train_nll=float(loss(model,x,g)),heldout_nll=float(loss(model,vx,vg)))
        history.append(record);print(record,flush=True)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"audio").mkdir();(a.out/"midi").mkdir()
    # Store actual training history and provenance, not a claim of independent musical generalization.
    report=dict(training_titles=[r["title"] for r,s,e in train],heldout_titles=[r["title"] for r,s,e in held],
                source="existing generated Beat-Paradise catalog only",unknown_heldout=float((vx==2).float().mean()),
                vocab_sizes=list(map(len,voc)),parameters=sum(p.numel() for p in model.parameters()),history=history,
                seed=a.seed)
    (a.out/"training.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    torch.save(dict(state=model.state_dict(),vocabulary=voc,genres=genres),a.out/"model.pt")
    tracks=[];failures=[];diagnostics={}
    for gi,genre in enumerate(a.genres):
        if genre not in by:continue
        row,stage,_=next((x for x in held if x[1]["genre"]==genre),by[genre][0])
        # Paired seeds; both modes share the initial random stream, tempo and instruments.
        for mode in ("ordinary","expectation"):
            for attempt in range(4):
                seed=a.seed+gi*100+attempt
                try:
                    frames,diag=generate(model,voc,genres.index(genre),mode,seed)
                    events=decode(frames,voc,row["programs"])
                    item=candidate(row,stage,events,"full",seed,"RelationLM-v1")
                    score=item["score"];score["swing"]=row["swing"];item["stage"]["swing"]=row["swing"]
                    validate(score,item["stage"])
                    ident=hashlib.sha256(f"{genre}:{mode}:{seed}".encode()).hexdigest()[:16]
                    score["file"]=ident+".mp3"
                    manifest=render(score,a.out/"audio"/score["file"])
                    midi(score,a.out/"midi"/(ident+".mid"))
                    tracks.append(dict(id=ident,genre=genre,seed=seed,model="RelationLM-v1/"+mode,
                                       audio="audio/"+score["file"],midi="midi/"+ident+".mid",metrics=item["metrics"],**manifest))
                    diagnostics[ident]=diag
                    print("VALID",genre,mode,seed,flush=True);break
                except (ValueError,RuntimeError) as exc:
                    failures.append(dict(genre=genre,mode=mode,seed=seed,error=str(exc)))
                    print("REJECT",genre,mode,str(exc),flush=True)
    if not tracks: raise RuntimeError("No valid output")
    random.Random(a.seed).shuffle(tracks)
    batch=hashlib.sha256(json.dumps([x["id"] for x in tracks]).encode()).hexdigest()[:12]
    payload=dict(version=1,batch=batch,tracks=tracks,failures=failures)
    (a.out/"catalog.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    (a.out/"expectation.json").write_text(json.dumps(diagnostics,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8")
    html=html.replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("Valid candidates:",len(tracks),"rejections:",len(failures),flush=True)
if __name__=="__main__":main()
