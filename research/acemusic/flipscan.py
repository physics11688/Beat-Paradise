# Is the beat grid half a beat off? Snare backbeat and kick downbeats, 16 steps a bar.
import json,re,sys,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
game=sys.argv[1];only=set(sys.argv[2].split(',')) if len(sys.argv)>2 and sys.argv[2] else None
man={t['title']:t for t in json.load(open(game+'/audio/manifest.json'))['tracks']}
html=open(game+'/index.html').read();st=json.loads(re.search(r"^const stages=(.*);$",html,re.M)[1])
R=22050;H=128
def prof(tr,n,lo,hi):
  y=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',game+'/audio/'+tr['file'],'-ac','1','-ar',str(R),'-af',f'highpass=f={lo},lowpass=f={hi}','-f','s16le','-'],capture_output=True).stdout,np.int16).astype(float)
  fr=y[:len(y)//H*H].reshape(-1,H);e=np.sqrt((fr**2).mean(1));d=np.maximum(0,np.diff(e,prepend=e[0]))
  p=60/tr['bpm'];acc=np.zeros(16)
  for k in range(n):
    for j in range(16):
      i=int((k*4+j*.25)*p*R/H);acc[j]+=d[max(0,i-2):i+3].max() if i<len(d) else 0
  return acc/acc.max()
def one(s):
  tr=man[s['title']];n=len(s['levels']['hard'])
  k,sn=prof(tr,n,30,150),prof(tr,n,180,2500)
  back=lambda o:sn[(4+o)%16]+sn[(12+o)%16]; down=lambda o:k[(0+o)%16]+k[(8+o)%16]
  sc={o:back(o)+.5*down(o) for o in (0,2,-2)}
  best=max(sc,key=sc.get)
  return s['title'],s.get('swing',0),round(sc[0],2),round(sc[2],2),round(sc[-2],2),best if sc[best]>1.15*sc[0] else 0
todo=[s for s in st if not only or s['title'] in only]
with ThreadPoolExecutor(6) as ex:
  res=list(ex.map(one,todo))
for r in res:print(*r,flush=True)
print('FLIP',json.dumps({r[0]:r[5]/4 for r in res if r[5]},ensure_ascii=False))
