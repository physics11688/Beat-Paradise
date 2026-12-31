# Beat phase by librosa's beat tracker (and PLP), relative to the game's grid: share of tracked
# beats near our beats (0) vs near our off-beats (0.5). Genre-independent cross-check.
import json,re,sys,subprocess,numpy as np,librosa
from concurrent.futures import ProcessPoolExecutor
game=sys.argv[1];genres=set(sys.argv[2].split(','))
man={t['title']:t for t in json.load(open(game+'/audio/manifest.json'))['tracks']}
html=open(game+'/index.html').read();st=json.loads(re.search(r"^const stages=(.*);$",html,re.M)[1])
def one(s):
  tr=man[s['title']];p=60/tr['bpm'];R=22050
  y=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',game+'/audio/'+tr['file'],'-ac','1','-ar',str(R),'-f','s16le','-'],capture_output=True).stdout,np.int16).astype(np.float32)/32768
  env=librosa.onset.onset_strength(y=y,sr=R,hop_length=256)
  _,bt=librosa.beat.beat_track(onset_envelope=env,sr=R,hop_length=256,bpm=tr['bpm'],tightness=400,units='time')
  ph=((bt/p)%1)
  near0=np.mean((ph<.2)|(ph>.8));near5=np.mean(abs(ph-.5)<.2)
  pulse=librosa.beat.plp(onset_envelope=env,sr=R,hop_length=256,tempo_min=tr['bpm']*.9,tempo_max=tr['bpm']*1.1)
  ft=np.arange(len(pulse))*256/R;pk=ft[librosa.util.localmax(pulse)];pp=(pk/p)%1
  return s['title'],s['genre'],round(float(near0),2),round(float(near5),2),round(float(np.mean((pp<.2)|(pp>.8))),2),round(float(np.mean(abs(pp-.5)<.2)),2)
todo=[s for s in st if s['genre'] in genres]
with ProcessPoolExecutor(6) as ex:
  for r in ex.map(one,todo):print(*r,flush=True)
