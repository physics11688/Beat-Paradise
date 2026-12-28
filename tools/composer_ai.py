#!/usr/bin/env python3
"""Experimental pretrained symbolic composer; never publishes or edits the catalog."""
import argparse
import collections
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Game genre -> canonical Prism genre. Subgenres in the same group are not
# independently learned controls; the existing instrument palette differentiates them.
GENRES = {
    "pop":"pop", "citypop":"pop", "rock":"rock", "funk":"hip-hop",
    "latin":"latin", "bossa":"latin", "samba":"latin", "electro":"dance-electronic",
    "chiptune":"dance-electronic", "march":"classical", "ballad":"pop",
    "hiphop":"hip-hop", "ska":"hip-hop", "jazz":"jazz", "fusion":"jazz",
    "bigband":"jazz", "orchestra":"classical", "celtic":"folk",
}
CHANNELS = (0, 1, 2, 9)
GRID = 4  # subdivisions per quarter note; intentionally no triplets in v1

def load_catalog(root=ROOT):
    rows = json.loads((root/"tools/audio-score.json").read_text(encoding="utf-8"))["tracks"]
    html = (root/"docs/index.html").read_text(encoding="utf-8")
    match = re.search(r"^const stages=(.*);$", html, re.M)
    if not match:
        raise ValueError("stage array not found")
    # AI-composed stages (research/jpop/game_song.py) carry their own recording, not a catalog score.
    stages = [s for s in json.loads(match[1]) if s.get("source") != "ai-jpop"]
    if len(rows) != len(stages):
        raise ValueError("catalog size mismatch")
    for row, stage in zip(rows, stages):
        if (row["title"], row["bpm"], row["bars"]) != (stage["title"], stage["bpm"], len(stage["bars"])):
            raise ValueError("catalog mismatch: "+row["title"])
    return rows, stages

def make_seed(row, mode, Score, Track, Bar, Note):
    bars = row["bars"]
    if bars not in (4, 8, 12, 16):
        raise ValueError("unsupported model context")
    tracks = [Track(instrument=row["programs"][ch] if ch != 9 else 0,
                    track_type="drum" if ch == 9 else "melodic",
                    bars=[Bar() for _ in range(bars)]) for ch in CHANNELS]
    if mode == "melody":
        for ch, t, n, d, v in row["events"]:
            if ch not in (0, 1, 9):
                continue
            b = int(t // 4)
            start = round((t - b*4)*480)
            # Seed notes are clipped at the bar boundary, as required by the representation.
            duration = min(round(d*480), 1920-start)
            if 0 <= b < bars and duration > 0:
                tracks[CHANNELS.index(ch)].bars[b].notes.append(
                    Note(pitch=n, velocity=v, onset_ticks=start, duration_ticks=duration))
    return Score(tracks=tracks, resolution=480, tempo=round(60000000/row["bpm"]))

def extract(score, bars):
    if score.resolution <= 0 or len(score.tracks) != 4:
        raise ValueError("unexpected generated track layout")
    events = []
    for ch, track in zip(CHANNELS, score.tracks):
        if len(track.bars) != bars or track.track_type != ("drum" if ch == 9 else "melodic"):
            raise ValueError("unexpected track type or bar count")
        for i, bar in enumerate(track.bars):
            if (bar.ts_numerator, bar.ts_denominator) != (4,4):
                raise ValueError("only 4/4 supported")
            for n in bar.notes:
                t = i*4 + n.onset_ticks/score.resolution
                d = min(n.duration_ticks/score.resolution, bars*4-t)
                if 0 <= t < bars*4 and d > 0 and 0 <= n.pitch <= 127 and 1 <= n.velocity <= 127:
                    events.append([ch,t,n.pitch,d,n.velocity])
    return events

def normalize_lead(events, bars):
    """One hit per grid position; retain highest note at simultaneous onsets."""
    total = bars*4*GRID
    by = {}
    for ch,t,n,d,v in events:
        if ch != 2:
            continue
        a = round(t*GRID)
        if not 0 <= a < total:
            continue
        end = min(total, max(a+1, round((t+d)*GRID)))
        if a not in by or n > by[a][0]:
            by[a] = (n,end,v)
    positions = sorted(by)
    out = []
    for i,a in enumerate(positions):
        n,end,v = by[a]
        end = min(end, positions[i+1] if i+1 < len(positions) else total)
        out.append([2,a/GRID,n,(end-a)/GRID,v])
    return out

def chart(lead,bars):
    spans = [(round(t*GRID), round((t+d)*GRID)) for _,t,_,d,_ in lead]
    result = []
    for b in range(bars):
        start,stop = b*16,(b+1)*16
        tokens = []
        def emit(a,z,hit,continuation=False):
            first = True
            while a < z:
                local = a-start
                d = next(k for k in (16,8,4,3,2,1)
                         if a+k <= z and (local//4 == (local+k-1)//4 if k==3 else local%k==0))
                tokens.append([d/GRID,int(hit),0,int(hit and (continuation or not first))])
                a += d
                first = False
        pos = start
        for a,z in spans:
            if z <= start or a >= stop:
                continue
            x,y = max(a,start),min(z,stop)
            emit(pos,x,False)
            emit(x,y,True,a<start)
            pos = y
        emit(pos,stop,False)
        result.append(tokens)
    return result

def validate(row,stage):
    if (row["title"],row["bpm"],row["bars"]) != (stage["title"],stage["bpm"],len(stage["bars"])):
        raise ValueError("stage/score metadata mismatch")
    hits = []
    for i,bar in enumerate(stage["bars"]):
        t = i*4
        for d,hit,accent,tie in bar:
            if d not in (.25,.5,.75,1,2,4):
                raise ValueError("unsupported notation duration")
            if hit and not tie:
                hits.append(t)
            t += d
        if t != (i+1)*4:
            raise ValueError("incorrect bar length")
    lead = [e for e in row["events"] if e[0]==2]
    if not lead or hits != [e[1] for e in lead]:
        raise ValueError("chart/audio target mismatch")
    if any(a[1]+a[3] > b[1]+1e-9 for a,b in zip(lead,lead[1:])):
        raise ValueError("overlapping lead")
    for ch,t,n,d,v in row["events"]:
        if ch not in CHANNELS or not (0<=t<t+d<=row["bars"]*4+1e-8 and 0<=n<=127 and 1<=v<=127):
            raise ValueError("invalid event")

def metrics(lead,bars):
    pitches = [e[2] for e in lead]
    steps = [b-a for a,b in zip(pitches,pitches[1:])]
    rhythm = [round((b[1]-a[1])*GRID) for a,b in zip(lead,lead[1:])]
    cells = list(zip(steps,rhythm))
    motifs = collections.Counter(tuple(cells[i:i+3]) for i in range(max(0,len(cells)-2)))
    repeat = sum(v-1 for v in motifs.values())/max(1,sum(motifs.values()))
    coverage = len({int(e[1]//4) for e in lead})/bars
    span = max(pitches)-min(pitches) if pitches else 0
    leaps = sum(abs(x)>7 for x in steps)/max(1,len(steps))
    # These are engineering selection heuristics, NOT validated musical preference.
    rank = 2*coverage + min(span,18)/18 + min(repeat,.35)*2 - max(0,repeat-.6)*3 - max(0,leaps-.25)*2
    return dict(notes=len(lead),pitch_span=span,motif_repeat=repeat,bar_coverage=coverage,large_leaps=leaps,rank=rank)

def candidate(row, stage, events, mode, seed, model):
    lead = normalize_lead(events,row["bars"])
    if len(lead)<row["bars"]*2:
        raise ValueError("too few playable onsets")
    backing = [e for e in (row["events"] if mode=="melody" else events) if e[0]!=2]
    if mode=="full" and not all(any(e[0]==ch for e in backing) for ch in (0,1,9)):
        raise ValueError("missing arrangement role")
    title = "AI "+stage["title"]+" "+str(seed)
    new = dict(title=title,bpm=row["bpm"],bars=row["bars"],
               swing=row["swing"] if mode=="melody" else .5,
               file="ai-"+str(seed)+"-"+re.sub(r"[^a-z0-9]+","-",stage["title"].lower()).strip("-")+".mp3",
               programs=row["programs"],events=sorted(backing+lead,key=lambda e:(e[1],e[0],e[2])),
               target={"channel":2})
    st = dict(stage,title=title,bars=chart(lead,row["bars"]),swing=new["swing"],
              desc="AI candidate / "+model)
    validate(new,st)
    return dict(score=new,stage=st,metrics=metrics(lead,row["bars"]),seed=seed,mode=mode,model=model)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genres",nargs="+",choices=sorted(GENRES),default=list(GENRES))
    p.add_argument("--mode",choices=("melody","full"),default="melody")
    p.add_argument("--backend",choices=("prism","markov"),default="prism")
    p.add_argument("--model",default="prism_medium")
    p.add_argument("--checkpoint",type=Path,help="authorized local checkpoint")
    p.add_argument("--accept-research-license",action="store_true")
    p.add_argument("--candidates",type=int,default=3)
    p.add_argument("--seed",type=int,default=20261216)
    p.add_argument("--output",type=Path,default=Path("composer-output/candidates.json"))
    p.add_argument("--list-genres",action="store_true")
    args=p.parse_args()
    if args.list_genres:
        print(json.dumps(GENRES,indent=2));return
    if args.candidates<1:
        p.error("candidates must be positive")
    if args.backend=="markov":
        if args.mode!="melody":
            p.error("markov currently supports melody mode with fixed accompaniment")
        from markov_composer import catalog_candidates
        rows,stages=load_catalog()
        output,failures=catalog_candidates(rows,stages,args.genres,args.candidates,args.seed)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps({"version":1,"candidates":output,"failures":failures},ensure_ascii=False,indent=2),encoding="utf-8")
        print(f"Markov candidates: {len(output)}, rejected: {len(failures)}")
        if not output:
            raise SystemExit("No valid Markov candidates")
        return
    if not args.checkpoint and not args.accept_research_license:
        p.error("Hosted weights require approved research/education access; use an authorized local checkpoint or explicitly accept the research-use restriction.")
    from midigpt import Score,Track,Bar,Note
    from midigpt.inference import InferenceEngine,GenerationRequest,InferenceConfig,TrackPrompt
    engine=(InferenceEngine.from_checkpoint(str(args.checkpoint)) if args.checkpoint
            else InferenceEngine.from_pretrained(args.model))
    rows,stages=load_catalog()
    output=[]
    failures=[]
    for genre in args.genres:
        pairs=[(r,s) for r,s in zip(rows,stages) if s.get("genre")==genre]
        if not pairs:
            failures.append({"genre":genre,"error":"no template"});continue
        row,stage=pairs[0]
        for j in range(args.candidates):
            seed=args.seed+len(output)+len(failures)
            try:
                score=make_seed(row,args.mode,Score,Track,Bar,Note)
                prompts=[TrackPrompt(id=i,bars=list(range(row["bars"])) if args.mode=="full" or ch==2 else [],
                                     autoregressive=True,controls={"time_signature":0})
                         if args.mode=="full" or ch==2 else TrackPrompt(id=i,bars=[])
                         for i,ch in enumerate(CHANNELS)]
                req=GenerationRequest(tracks=prompts,config=InferenceConfig(seed=seed,temperature=.95,top_p=.95,model_dim=row["bars"],mask_mode="attention"),
                                      controls={"genre":GENRES[genre]})
                result=engine.session(score,req).run()
                item=candidate(row,stage,extract(result,row["bars"]),args.mode,seed,args.model if not args.checkpoint else args.checkpoint.name)
                item["genre"]=genre;item["condition"]=GENRES[genre]
                output.append(item)
                print(genre,seed,item["metrics"],flush=True)
            except (ValueError,RuntimeError) as exc:
                failures.append({"genre":genre,"seed":seed,"error":str(exc)})
                print("REJECT",genre,seed,str(exc),flush=True)
    output.sort(key=lambda x:(x["genre"],-x["metrics"]["rank"]))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({"version":1,"candidates":output,"failures":failures},ensure_ascii=False,indent=2),encoding="utf-8")
    if not output:
        raise SystemExit("No valid candidates; see "+str(args.output))

if __name__=="__main__":
    main()

