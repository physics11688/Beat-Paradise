#!/usr/bin/env python3
"""Render the original score catalog with FluidSynth/TimGM6mb, never in the browser."""
import json, math, os, pathlib, shutil, struct, subprocess, tempfile, array, sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
SF=pathlib.Path(os.environ.get("SOUNDFONT","/usr/share/sounds/sf2/TimGM6mb.sf2"))
OUT=ROOT/"docs/audio"
PPQ=960
RATE=44100

def run(*args):
    return subprocess.run([str(a) for a in args],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE).stdout

def vlq(n):
    a=[n&127]
    while n>127:
        n>>=7
        a.insert(0,(n&127)|128)
    return bytes(a)

def swing(b,r):
    i=math.floor(b); f=b-i
    return i+(2*r*f if f<=.5 else r+2*(1-r)*(f-.5))

def midi(row,path):
    tempo=round(60_000_000/row["bpm"])
    e=[(0,0,b"\xff\x51\x03"+tempo.to_bytes(3,"big"))]
    for ch,pr in enumerate(row["programs"]):
        e.extend([(0,0,bytes([0xc0|ch,pr])),(0,0,bytes([0xb0|ch,7,100])),(0,0,bytes([0xb0|ch,10,[64,45,78][ch]]))])
    e.extend([(0,0,bytes([0xb9,7,95])),(0,0,bytes([0xb9,10,64]))])
    # Shorten repeated notes before their next onset, so note-offs never truncate newer voices.
    by={}
    for ch,t,n,d,v in row["events"]:
        by.setdefault((ch,n),[]).append((t,d,v))
    for (ch,n),notes in by.items():
        notes.sort()
        for i,(t,d,v) in enumerate(notes):
            a=round(PPQ*swing(t,row["swing"])); b=round(PPQ*swing(t+d,row["swing"]))
            if i+1<len(notes): b=min(b,round(PPQ*swing(notes[i+1][0],row["swing"])))
            if b<=a: continue
            e.extend([(a,2,bytes([0x90|ch,n,v])),(b,1,bytes([0x80|ch,n,0]))])
    end=round(row["bars"]*4*PPQ)
    e.append((end,3,b"\xff\x2f\x00"))
    e.sort(key=lambda v:(v[0],v[1]))
    data=bytearray(); prev=0
    for tick,_,msg in e:
        data+=vlq(tick-prev)+msg;prev=tick
    path.write_bytes(b"MThd"+struct.pack(">IHHH",6,0,1,PPQ)+b"MTrk"+struct.pack(">I",len(data))+data)

def inspect(path):
    b=run("ffmpeg","-v","error","-i",path,"-f","f32le","-ac","2","-ar",str(RATE),"-")
    samples=array.array("f");samples.frombytes(b)
    if sys.byteorder!="little": samples.byteswap()
    if not samples or any(not math.isfinite(x) for x in samples): raise ValueError("invalid waveform")
    peak=max(abs(x) for x in samples)
    rms=math.sqrt(sum(x*x for x in samples)/len(samples))
    return peak,rms,len(samples)/(2*RATE)

def main():
    if not SF.exists(): raise FileNotFoundError(SF)
    for tool in ("fluidsynth","ffmpeg"):
        if not shutil.which(tool): raise RuntimeError(tool+" not installed")
    score=json.loads((ROOT/"tools/audio-score.json").read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=pathlib.Path(tmp)
        for row in score["tracks"]:
            mid=tmp/"score.mid"; wav=tmp/"raw.wav"; out=OUT/row["file"]
            midi(row,mid)
            run("fluidsynth","-ni","-R","0","-C","0","-g","0.6","-r",str(RATE),"-F",wav,SF,mid)
            raw_peak,raw_rms,_=inspect(wav)
            if not 0.001<raw_peak<.999: raise ValueError(f"{row['title']}: raw peak {raw_peak}")
            seconds=row["bars"]*4*60/row["bpm"]
            # Trim the renderer's extra silence, keep a short release, and avoid an abrupt end.
            length=seconds+.35
            gain=min(.70/raw_peak,.115/max(raw_rms,1e-6))
            filt=f"volume={gain:.8f},afade=t=out:st={seconds:.6f}:d=0.35"
            run("ffmpeg","-v","error","-y","-i",wav,"-af",filt,"-t",f"{length:.6f}","-c:a","libmp3lame","-b:a","160k",out)
            peak,rms,duration=inspect(out)
            if not .002<peak<.90 or not seconds-.04<=duration<=seconds+1: raise ValueError(f"{row['title']}: bad output {peak=} {duration=}")
            item={k:row[k] for k in ("title","bpm","bars","swing","file")}
            item.update(peak=round(peak,5),rms=round(rms,5),duration=round(duration,5))
            rows.append(item);print(f"{len(rows):3}/{len(score['tracks'])} {row['title']}: peak={peak:.3f}, rms={rms:.3f}",flush=True)
    (OUT/"manifest.json").write_text(json.dumps({"version":1,"soundfont":"TimGM6mb","tracks":rows},indent=2,ensure_ascii=False))
    print("Validated",len(rows),"recordings")

if __name__=="__main__": main()
