"""A dependency-free, variable-context symbolic melody generator.

The existing accompaniment is kept fixed. Train on paired melody and backing;
learn bar rhythm and interval transitions, not a table of artificial rules.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random

GRID = 4
BAR = 16
INTERVALS = tuple(range(-36, 37))

@dataclass
class Piece:
    name: str
    bars: int
    # (grid onset, MIDI pitch, grid duration)
    lead: list
    # For every grid instant: (bass pitch class, pitch-class mask).
    harmony: list

def make_piece(name, bars, lead, backing):
    total = bars * BAR
    # Merge coinciding lead onsets and prevent overlapping melodic notes.
    by = {}
    for t, p, d in lead:
        if 0 <= t < total and 0 <= p <= 127 and d > 0:
            if t not in by or p > by[t][0]:
                by[t] = (p, d)
    times = sorted(by)
    melody = [(t, by[t][0], min(by[t][1], total-t,
                              times[i+1]-t if i+1 < len(times) else total-t))
              for i,t in enumerate(times)]
    active = [[] for _ in range(total)]
    for t,p,d in backing:
        if 0 <= p <= 127 and d > 0:
            for i in range(max(0,t),min(total,t+d)):
                active[i].append(p)
    harmony = []
    prev = (-1,0)
    for ps in active:
        if ps:
            bass = min(ps)%12
            mask = sum(1 << p for p in {x%12 for x in ps})
            prev = (bass,mask)
        harmony.append(prev)
    return Piece(name,bars,melody,harmony)

def catalog_piece(row):
    def event(e):
        return (round(e[1]*GRID), int(e[2]), max(1,round(e[3]*GRID)))
    return make_piece(row["title"],row["bars"],
                      [event(e) for e in row["events"] if e[0]==2],
                      [event(e) for e in row["events"] if e[0] in (0,1)])

class Chain:
    """Interpolated suffix n-grams with hierarchical feature backoff.

    Each longer context is interpolated according to its support rather than
    assuming a single observation is certain. The zero-order base has smoothing.
    """
    def __init__(self, order, alphabet=None, alpha=8.0):
        if not 0 <= order <= 8:
            raise ValueError("order must be 0..8")
        self.order = order
        self.alpha = alpha
        self.alphabet = alphabet
        self.tables = defaultdict(Counter)
        self.vocab = Counter()
        self.total = 0
        self.pruned = 0

    def keys(self, history, features):
        # Most general first; longer suffixes and detailed features refine it.
        suffix = tuple(history[-self.order:]) if self.order else ()
        for k in range(len(suffix)+1):
            s = suffix[-k:] if k else ()
            for j in range(min(len(features), 2 if k>=2 else len(features))+1):
                yield (s, tuple(features[:j]))

    def refinements(self, history, features):
        # At each suffix length use one sufficiently supported feature view.
        # Avoid counting the same singleton repeatedly through nested contexts.
        suffix = tuple(history[-self.order:]) if self.order else ()
        for k in range(len(suffix)+1):
            tail=suffix[-k:] if k else ()
            top=min(len(features),2 if k>=2 else len(features))
            for j in range(top, -1, -1):
                if not k and not j:
                    continue
                c=self.tables.get((tail,tuple(features[:j])))
                if c and sum(c.values()) >= (4 if k>=2 else 2):
                    yield c
                    break

    def observe(self, history, features, symbol):
        self.vocab[symbol] += 1
        self.total += 1
        for key in self.keys(history,features):
            self.tables[key][symbol] += 1

    def prune(self, limit=300000):
        # Keep lower-order counts and widely supported suffixes. This bounds
        # memory for multi-era corpora; discarded contexts fall back normally.
        excess=len(self.tables)-limit
        if excess<=0:
            return
        rare=[k for k,c in self.tables.items() if len(k[0])>=2 and sum(c.values())<4]
        for k in rare[:excess]:
            del self.tables[k]
            self.pruned+=1

    def distribution(self, history, features):
        support = self.alphabet or tuple(sorted(self.vocab))
        if not support:
            raise ValueError("model has no training observations")
        counts = self.tables.get(((),()),{})
        n = sum(counts.get(x,0) for x in support)
        p = {x:(counts.get(x,0)+.05)/(n+.05*len(support)) for x in support}
        for c in self.refinements(history,features):
            n = sum(c.values())
            w = n/(n+self.alpha*max(1,len(c)))
            for x in p:
                p[x] = (1-w)*p[x]+w*c.get(x,0)/n
        return p

    def probability(self, history, features, symbol):
        if self.alphabet is not None and symbol not in self.alphabet:
            return 1e-12
        if self.alphabet is None and symbol not in self.vocab:
            return 1e-12
        support = self.alphabet or self.vocab
        n = self.total
        p = (self.vocab.get(symbol,0)+.05)/(n+.05*len(support))
        for c in self.refinements(history,features):
            n = sum(c.values())
            w = n/(n+self.alpha*len(c))
            p = (1-w)*p+w*c.get(symbol,0)/n
        return p

def phase(t):
    return (t%4, (t%BAR)//4)

def pitch_features(piece,t,prev,d):
    bass,mask = piece.harmony[t]
    # Back off from full harmonic context to beat, then simply the interval.
    # All terms are transposition-invariant.
    rel = -1 if bass < 0 else (prev-bass)%12
    quality = 0 if bass < 0 else sum(1<<((pc-bass)%12) for pc in range(12) if mask>>pc&1)
    return (*phase(t), min(d,8), rel, quality)

def patterns(piece):
    out=[[] for _ in range(piece.bars)]
    for t,p,d in piece.lead:
        out[t//BAR].append((t%BAR,min(d,BAR-t%BAR)))
    return [tuple(p) for p in out]

def bar_pattern(piece,b):
    return patterns(piece)[b]

def rhythm_features(b):
    return (b%2,b%4)

class Model:
    def __init__(self, order=6):
        self.pitch=Chain(order,INTERVALS)
        # A second chain treats complete bars as states. A shorter order is
        # appropriate here because a bar contains many notes.
        self.rhythm=Chain(min(order,3))
        self.order=order

    def learn(self,piece):
        history=[]
        for (t0,p0,d0),(t,p,d) in zip(piece.lead,piece.lead[1:]):
            v=p-p0
            if v not in INTERVALS:
                history.clear()
                continue
            self.pitch.observe(history,pitch_features(piece,t,p0,d),v)
            history.append(v)
            history=history[-max(1,self.order):]
        history=[]
        for b,pat in enumerate(patterns(piece)):
            self.rhythm.observe(history,rhythm_features(b),pat)
            history.append(pat)
        self.pitch.prune()
        self.rhythm.prune()

    def score(self,piece):
        result={"pitch":[0.,0],"bar_rhythm":[0.,0]}
        history=[]
        for (_,p0,_),(t,p,d) in zip(piece.lead,piece.lead[1:]):
            v=p-p0
            if v not in INTERVALS:
                history.clear()
                continue
            prob=self.pitch.probability(history,pitch_features(piece,t,p0,d),v)
            result["pitch"][0]-=math.log2(max(1e-12,prob))
            result["pitch"][1]+=1
            history.append(v)
            history=history[-max(1,self.order):]
        history=[]
        # Unseen entire bar patterns are evaluated as OOV, not assigned
        # an invented probability mass or silently dropped from the report.
        oov=0
        for b,pat in enumerate(patterns(piece)):
            if pat in self.rhythm.vocab:
                prob=self.rhythm.probability(history,rhythm_features(b),pat)
                result["bar_rhythm"][0]-=math.log2(max(1e-12,prob))
                result["bar_rhythm"][1]+=1
            else:
                oov+=1
            history.append(pat)
        result["rhythm_oov"]=oov
        return result

def choose(rng,weights):
    if not weights:
        raise ValueError("no legal continuation")
    items=list(weights)
    return rng.choices(items,weights=[weights[x] for x in items],k=1)[0]

def generate(model, piece, seed, memory=True):
    rng=random.Random(seed)
    # Compose rhythm from observed bars, never from a reference tune.
    # Preserve a new two-bar theme and give later phrases its rhythm/contour.
    rhythm=[];slots=[]
    for b in range(piece.bars):
        if memory and b>=4 and b%8 in (4,5):
            pat=rhythm[b%8-4]
        else:
            p=model.rhythm.distribution(rhythm,rhythm_features(b))
            # Game preview constraint: at least two attacks per measure.
            # Learned bar patterns remain intact; rests within bars are allowed.
            p={k:v for k,v in p.items() if len(k)>=2}
            pat=choose(rng,p)
        rhythm.append(pat)
        slots.extend((b*BAR+t,d) for t,d in pat)
    if len(slots)<piece.bars*2:
        raise ValueError("insufficient rhythmic onsets")
    # Match the original register, not its pitch sequence.
    pitches=sorted(p for _,p,_ in piece.lead)
    center=pitches[len(pitches)//2] if pitches else 67
    low=max(42,center-14);high=min(94,center+14)
    local=Chain(model.order,INTERVALS)
    history=[];lead=[];theme={}
    for i,(t,d) in enumerate(slots):
        d=min(d,slots[i+1][0]-t if i+1<len(slots) else piece.bars*BAR-t)
        bass,mask=piece.harmony[t]
        if i==0:
            options=[p for p in range(low,high+1) if not mask or mask>>(p%12)&1]
            p=min(options,key=lambda n:abs(n-center))
        else:
            prev=lead[-1][1]
            feat=pitch_features(piece,t,prev,d)
            prob=model.pitch.distribution(history,feat)
            if memory and local.vocab:
                short=local.distribution(history,feat)
                prob={k:.85*v+.15*short[k] for k,v in prob.items()}
            weights={}
            for v,w in prob.items():
                n=prev+v
                if not low<=n<=high:
                    continue
                # Strong-position harmony is a soft condition, not a ban on
                # dissonance, suspensions, or chromatic passing notes.
                if mask and t%GRID==0:
                    w*=1.30 if mask>>(n%12)&1 else .75
                if i==len(slots)-1 and mask and not mask>>(n%12)&1:
                    continue
                # Recall intervals from the newly generated theme (no corpus
                # excerpt replay). Harmonic context remains free to adapt it.
                offset=t%(8*BAR)
                if memory and 4*BAR<=offset<6*BAR:
                    old=theme.get(offset-4*BAR)
                    if old is not None:
                        w*=5 if v==old else 1.6 if abs(v-old)<=2 else 1
                weights[v]=w
            v=choose(rng,weights)
            p=prev+v
            local.observe(history,feat,v)
            history.append(v)
            if t<2*BAR:
                theme[t]=v
        lead.append((t,p,d))
    return [[2,t/GRID,p,d/GRID,84 if t%GRID==0 else 76] for t,p,d in lead]

def catalog_candidates(rows,stages,genres,count,seed):
    from composer_ai import candidate, GENRES
    pairs=list(zip(rows,stages))
    output=[];failures=[]
    for genre in genres:
        options=[(r,s) for r,s in pairs if s.get("genre")==genre]
        if not options:
            failures.append({"genre":genre,"error":"no template"})
            continue
        target,stage=options[0]
        # Leave the target composition out; use its genre family where sparse.
        training=[r for r,s in pairs if r is not target and
                  GENRES.get(s.get("genre"))==GENRES[genre]]
        if not training:
            training=[r for r,s in pairs if r is not target and s.get("genre")]
        model=Model(6)
        for r in training:
            model.learn(catalog_piece(r))
        piece=catalog_piece(target)
        for j in range(count):
            sd=seed+len(output)+len(failures)
            try:
                events=generate(model,piece,sd)
                item=candidate(target,stage,events,"melody",sd,"markov-v6")
                item.update(genre=genre,condition=GENRES[genre],training_tracks=len(training))
                output.append(item)
            except ValueError as exc:
                failures.append(dict(genre=genre,seed=sd,error=str(exc)))
    return output,failures
