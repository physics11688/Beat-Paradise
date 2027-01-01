# Beat This! check of the game files: where the network hears beats and downbeats vs the game's grid
# Weights: model.safetensors from huggingface.co/safe-models/beat-this-final0 (set BEAT_THIS_WEIGHTS). Needs pip beat_this, einops, rotary-embedding-torch, soxr, safetensors.
# (beat 0 at t=0 of the game mp3, manifest bpm, bar = 4 beats). Prints beat phase (fraction of a beat)
# and the share of downbeats on each grid position 0..3.
import json,sys,subprocess,numpy as np,torch
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__file__),'btshim'))
from safetensors.torch import load_file
import beat_this.inference as I
from beat_this.model.beat_tracker import BeatThis
def lm(*a,**k):
  m=BeatThis(spect_dim=128,transformer_dim=512,ff_mult=4,n_layers=6,head_dim=32,stem_dim=32,dropout={'frontend':.1,'transformer':.2},sum_head=True,partial_transformers=True)
  m.load_state_dict(load_file(__import__('os').environ.get('BEAT_THIS_WEIGHTS','bt.safetensors')),strict=False);return m.eval()
I.load_model=lm;torch.set_num_threads(4)
a2b=I.Audio2Beats()
game=sys.argv[1];only=set(sys.argv[3].split(',')) if len(sys.argv)>3 and sys.argv[3] else None;out={}
for tr in json.load(open(game+'/audio/manifest.json'))['tracks']:
  if only and tr['title'] not in only:continue
  y=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',game+'/audio/'+tr['file'],'-ac','1','-ar','22050','-f','f32le','-'],capture_output=True).stdout,np.float32)
  beats,downs=a2b(y,22050);p=60/tr['bpm'];n=tr['bars']*4
  beats=beats[beats<n*p];downs=downs[downs<n*p]
  ph=(beats/p)%1;ang=np.angle(np.exp(2j*np.pi*ph).mean())/(2*np.pi)  # mean phase, -.5..+.5 beat
  conc=abs(np.exp(2j*np.pi*ph).mean())
  pos=np.zeros(4)
  for d in downs:pos[int(round(d/p-ang))%4]+=1
  pos=pos/max(1,pos.sum())
  # tempo ratio: beats per grid beat
  rate=len(beats)/n
  if rate>1.6:  # tracked at double tempo: phase on the half-beat grid, folded back to beats
    e=np.exp(2j*np.pi*((beats/(p/2))%1));ang=float(np.angle(e.mean())/(2*np.pi))/2;conc=abs(e.mean())
  out[tr['title']]=dict(phase=round(float(ang),3),conc=round(float(conc),2),down=[round(float(x),2) for x in pos],rate=round(rate,2))
  print(tr['title'],out[tr['title']],flush=True)
json.dump(out,open(sys.argv[2],'w'),ensure_ascii=False)
