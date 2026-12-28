#!/usr/bin/env python3
"""Render approved research candidates into a private, standalone game preview."""
import argparse
import json
import re
import tempfile
from pathlib import Path
from composer_ai import ROOT, validate
from render_audio import midi, run, inspect, SF, RATE

def select(data, per_genre):
    groups={}
    for item in data["candidates"]:
        validate(item["score"],item["stage"])
        groups.setdefault(item["genre"],[]).append(item)
    return [item for genre,items in sorted(groups.items())
            for item in sorted(items,key=lambda x:-x["metrics"]["rank"])[:per_genre]]

def render(row, destination):
    if not SF.is_file():
        raise FileNotFoundError(SF)
    seconds=row["bars"]*4*60/row["bpm"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp); mid=tmp/"score.mid"; wav=tmp/"raw.wav"
        midi(row,mid)
        run("fluidsynth","-ni","-R","0","-C","0","-g","0.6","-r",str(RATE),"-F",wav,SF,mid)
        peak,rms,_=inspect(wav)
        if not .001<peak<.999:
            raise ValueError("bad raw peak")
        gain=min(.70/peak,.115/max(rms,1e-6))
        run("ffmpeg","-v","error","-y","-i",wav,"-af",
            f"volume={gain:.8f},afade=t=out:st={seconds:.6f}:d=0.35",
            "-t",f"{seconds+.35:.6f}","-c:a","libmp3lame","-b:a","160k",destination)
    peak,rms,duration=inspect(destination)
    if not .002<peak<.90 or not seconds-.04<=duration<=seconds+1:
        raise ValueError("render validation failed")
    return dict({k:row[k] for k in ("title","bpm","bars","swing","file")},
                peak=round(peak,5),rms=round(rms,5),duration=round(duration,5))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"composer-output/preview")
    p.add_argument("--per-genre",type=int,default=1)
    a=p.parse_args()
    if a.per_genre<1:
        p.error("per-genre must be positive")
    dest=a.out.resolve()
    # Never write under the published docs directory or over existing files.
    if dest==ROOT.resolve() or (ROOT/"docs").resolve() in (dest,*dest.parents) or dest.exists():
        p.error("preview must be a new non-published directory")
    items=select(json.loads(a.input.read_text(encoding="utf-8")),a.per_genre)
    if not items:
        p.error("no valid candidates")
    names=[x["score"]["file"] for x in items]
    if len(names)!=len(set(names)) or any(not re.fullmatch(r"ai-[a-z0-9-]+\.mp3",n) for n in names):
        p.error("invalid or duplicate output filename")
    dest.mkdir(parents=True)
    audio=dest/"audio";audio.mkdir()
    manifest=[render(item["score"],audio/item["score"]["file"]) for item in items]
    html=(ROOT/"docs/index.html").read_text(encoding="utf-8")
    stages=json.dumps([x["stage"] for x in items],ensure_ascii=False,separators=(",",":"))
    html,n=re.subn(r"^const stages=.*;$",lambda _: "const stages="+stages+";",html,count=1,flags=re.M)
    if n!=1:
        raise ValueError("stage array not found")
    (audio/"manifest.json").write_text(json.dumps({"version":1,"soundfont":"TimGM6mb","tracks":manifest},ensure_ascii=False,indent=2),encoding="utf-8")
    (dest/"audio-isolation-sw.js").write_bytes((ROOT/"docs/audio-isolation-sw.js").read_bytes())
    (dest/"index.html").write_text(html,encoding="utf-8")
    print("Private preview:",dest)
    print("Run: python -m http.server 8765 --bind 127.0.0.1 --directory",dest)
if __name__=="__main__":
    main()
