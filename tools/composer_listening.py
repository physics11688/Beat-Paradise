"""First real text-conditioned model listening batch; no changes to game catalog."""
import argparse, hashlib, json, os, random, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PROMPTS={
 "pop":"An uplifting melodic pop song with a memorable recurring hook, piano, clean electric guitar, bass and drums, 108 BPM, 4/4, C major.",
 "jazz":"A melodic small-group swing jazz piece, tenor saxophone, jazz piano, walking acoustic bass and brushed drums, 128 BPM, 4/4, F major, a clear theme and answering phrases.",
 "rock":"An energetic melodic rock band with an electric guitar riff, bass and drums, 132 BPM, 4/4, A minor, contrasted verses and a catchy hook.",
 "latin":"A lively melodic Latin instrumental, syncopated piano, bass, congas and trumpet, 110 BPM, 4/4, with a recurring theme.",
 "citypop":"A nostalgic city pop instrumental, electric piano, clean guitar, melodic electric bass, alto saxophone, tight drums, lush seventh chords, 110 BPM, 4/4.",
 "electro":"A melodic electronic dance track with a memorable synth lead, rhythmic synth bass and drums, 125 BPM, 4/4.",
 "orchestra":"A lyrical cinematic orchestral piece, strings, woodwinds, brass and timpani, a memorable developing theme, 100 BPM, 4/4.",
 "funk":"A groovy funk band, syncopated bass, guitar, electric piano, horn riffs and drums, 106 BPM, 4/4.",
 "bossa":"A gentle bossa nova instrumental, nylon guitar, piano, flute, bass and light percussion, 112 BPM, 4/4.",
 "samba":"A lively samba with a clear melody, syncopated guitar, bass and Brazilian percussion, 140 BPM, 4/4.",
 "ballad":"A lyrical piano-led ballad with a clear expressive melody, bass and strings, 76 BPM, 4/4.",
 "hiphop":"A melodic hip hop instrumental with a laid-back drum groove, bass and electric piano, 92 BPM, 4/4.",
 "celtic":"A Celtic folk dance, fiddle, tin whistle and acoustic guitar, a memorable repeated phrase, 116 BPM.",
 "ska":"An energetic ska band with offbeat guitar, bass, brass melody and drums, 145 BPM, 4/4.",
 "march":"A bright concert march with brass, woodwinds and percussion, a memorable clear melody, 120 BPM, 4/4.",
 "bigband":"A swinging big band instrumental with saxophones, trumpets, trombones, piano, bass and drums, 136 BPM, 4/4.",
 "fusion":"A melodic jazz fusion instrumental with electric piano, bass, saxophone and drums, 114 BPM, 4/4.",
 "chiptune":"A melodic retro video game chiptune, synth lead and bass, crisp percussion, 124 BPM, 4/4."
}
def run(*a):
    subprocess.run([str(x) for x in a],check=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--genres",nargs="+",choices=list(PROMPTS),default=["pop","jazz","rock","latin","citypop","orchestra"])
    p.add_argument("--per-genre",type=int,default=2)
    p.add_argument("--tokens",type=int,default=768)
    p.add_argument("--seed",type=int,default=20261216)
    a=p.parse_args()
    if a.out.exists(): raise ValueError("Output must be a new directory")
    a.out.mkdir(parents=True)
    (a.out/"audio").mkdir(); (a.out/"midi").mkdir()
    sys.path.insert(0,str(a.upstream.resolve()))
    import torch, pickle
    from huggingface_hub import hf_hub_download, model_info
    from transformers import T5Tokenizer
    from model.transformer_model import Transformer
    import pretty_midi
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    repo="amaai-lab/text2midi"
    revision=model_info(repo).sha
    model_path=hf_hub_download(repo,"pytorch_model.bin",revision=revision)
    tok_path=hf_hub_download(repo,"vocab_remi.pkl",revision=revision)
    # The upstream tokenizer is a pickle. Only load the official artifact in an isolated runner.
    with open(tok_path,"rb") as f: remi=pickle.load(f)
    model=Transformer(len(remi),768,8,2048,18,1024,False,8,device=device)
    model.load_state_dict(torch.load(model_path,map_location="cpu",weights_only=True))
    model.to(device).eval()
    tokenizer=T5Tokenizer.from_pretrained("google/flan-t5-base")
    tracks=[]; failures=[]
    sf=os.environ.get("SOUNDFONT","/usr/share/sounds/sf2/TimGM6mb.sf2")
    for gi,genre in enumerate(a.genres):
        for j in range(a.per_genre):
            seed=a.seed+gi*a.per_genre+j
            torch.manual_seed(seed)
            prompt=PROMPTS[genre]
            print("Generating",genre,seed,flush=True)
            try:
                inputs=tokenizer(prompt,return_tensors="pt",padding=True,truncation=True).to(device)
                with torch.inference_mode():
                    result=model.generate(inputs.input_ids,inputs.attention_mask,max_len=a.tokens,temperature=.9)
                ident=hashlib.sha256(f"{repo}:{revision}:{seed}:{prompt}".encode()).hexdigest()[:16]
                midi=a.out/"midi"/(ident+".mid")
                remi.decode(result[0].tolist()).dump_midi(str(midi))
                pm=pretty_midi.PrettyMIDI(str(midi))
                duration=pm.get_end_time()
                count=sum(len(i.notes) for i in pm.instruments)
                if not 4<=duration<=180 or count<16: raise ValueError(f"invalid length/note count {duration}, {count}")
                wav=a.out/(ident+".wav")
                mp3=a.out/"audio"/(ident+".mp3")
                run("fluidsynth","-ni","-R","0","-C","0","-g","0.6","-r","44100","-F",wav,sf,midi)
                run("ffmpeg","-v","error","-y","-i",wav,"-af","loudnorm=I=-18:TP=-1.5:LRA=11","-t",str(duration+0.5),"-c:a","libmp3lame","-b:a","160k",mp3)
                wav.unlink()
                tracks.append(dict(id=ident,genre=genre,seed=seed,model=repo,revision=revision,prompt=prompt,audio="audio/"+mp3.name,midi="midi/"+midi.name,duration=duration,notes=count))
            except Exception as e:
                failures.append(dict(genre=genre,seed=seed,error=str(e)))
                print("Rejected",genre,str(e),flush=True)
    if not tracks: raise RuntimeError("No usable MIDI candidates: "+str(failures))
    random.Random(a.seed).shuffle(tracks)
    batch=hashlib.sha256(json.dumps([x["id"] for x in tracks]).encode()).hexdigest()[:12]
    payload=dict(version=1,batch=batch,tracks=tracks,failures=failures)
    (a.out/"catalog.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    html=(ROOT/"tools/composer_review.html").read_text(encoding="utf-8")
    html=html.replace("__CATALOG__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (a.out/"index.html").write_text(html,encoding="utf-8")
    print("Valid candidates:",len(tracks),"rejected:",len(failures),flush=True)
if __name__=="__main__": main()
