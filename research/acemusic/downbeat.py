# Where is beat 1? For each beat position in the bar (0..3 of the game's grid), how much the
# harmony changes there (chroma of the beat vs the beat before), how hard the bass/kick hits,
# and how often a new section starts there (energy jumps at 4-bar scale).
import json,re,sys,subprocess,numpy as np,librosa
from concurrent.futures import ProcessPoolExecutor
game=sys.argv[1];only=set(sys.argv[2].split(',')) if len(sys.argv)>2 and sys.argv[2] else None
man={t['title']:t for t in json.load(open(game+'/audio/manifest.json'))['tracks']}
html=open(game+'/index.html').read();st=json.loads(re.search(r"^const stages=(.*);$",html,re.M)[1])
def one(s):
  tr=man[s['title']];p=60/tr['bpm'];R=22050;H=512
  y=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',game+'/audio/'+tr['file'],'-ac','1','-ar',str(R),'-f','s16le','-'],capture_output=True).stdout,np.int16).astype(np.float32)/32768
  yh,yp=librosa.effects.hpss(y)
  ch=librosa.feature.chroma_cqt(y=yh,sr=R,hop_length=H)
  ft=lambda t:int(t*R/H)
  nb=int(len(y)/R/p)-1
  beats=[]
  for b in range(nb):
    a,z=ft(b*p),ft((b+1)*p)
    if z>ch.shape[1]:break
    v=ch[:,a:z].mean(1);beats.append(v/(np.linalg.norm(v)+1e-9))
  beats=np.array(beats)
  chg=np.r_[0,1-np.sum(beats[1:]*beats[:-1],1)]
  # low band attack (kick/bass) per beat
  yl=librosa.effects.preemphasis(yp,coef=-.97) if False else yp
  low=np.abs(librosa.stft(yp,n_fft=2048,hop_length=H))[:int(150/(R/2048))].sum(0)
  lowb=np.array([low[ft(b*p):ft(b*p)+3].max() if ft(b*p)+3<=len(low) else 0 for b in range(len(beats))])
  sc=[]
  for k in range(4):
    c=chg[k::4].mean() if len(chg[k::4]) else 0
    l=lowb[k::4].mean()
    sc.append((c,l))
  c=np.array([x[0] for x in sc]);l=np.array([x[1] for x in sc])
  c=c/c.max();l=l/l.max()
  tot=c+.5*l
  return s['title'],[round(x,2) for x in c],[round(x,2) for x in l],int(np.argmax(tot)),round(float(np.sort(tot)[-1]/np.sort(tot)[-2]),2)
todo=[s for s in st if not only or s['title'] in only]
with ProcessPoolExecutor(6) as ex:
  for r in ex.map(one,todo):print(*r,flush=True)
