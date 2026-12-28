#!/usr/bin/env python3
"""Inspect real generated MIDI, not rendered sound. Diagnostics are not taste scores."""
import argparse, collections, io, json, zipfile
from pathlib import Path
import pretty_midi

def inspect(pm):
    melodic=[i for i in pm.instruments if not i.is_drum]
    events=[(int(i.program),bool(i.is_drum),int(n.pitch),round(float(n.start),6),round(float(n.end),6))
            for i in pm.instruments for n in i.notes]
    return dict(seconds=round(float(pm.get_end_time()),3),
                tempo_bpm=[round(float(t),3) for t in pm.get_tempo_changes()[1]],
                notes=len(events), exact_duplicate_notes=len(events)-len(set(events)),
                melodic_tracks=len(melodic), melodic_tracks_at_most_3_notes=sum(len(i.notes)<=3 for i in melodic),
                melodic_track_counts=[len(i.notes) for i in melodic])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("artifact",type=Path)
    a=p.parse_args()
    with zipfile.ZipFile(a.artifact) as z:
        catalog=json.loads(z.read("catalog.json"))
        report=[dict(genre=x["genre"],id=x["id"],**inspect(pretty_midi.PrettyMIDI(io.BytesIO(z.read(x["midi"])))))
                for x in catalog["tracks"]]
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
