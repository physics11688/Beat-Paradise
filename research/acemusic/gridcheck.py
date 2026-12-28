# Direct check of the game files: fold onset strength on the game's own beat grid (manifest bpm, beat 0 at t=0).
import json,sys,numpy as np,librosa
sys.path.insert(0,__import__('os').path.dirname(__file__));from tempofit import dec,R
HOP=32;game=sys.argv[1];out={}
for tr in json.load(open(game+'/audio/manifest.json'))['tracks']:
  if not tr['file'].startswith('ai-ace'):continue
  y=dec(game+'/audio/'+tr['file'],1500);env=librosa.onset.onset_strength(y=y,sr=R,hop_length=HOP,n_fft=512,center=True)
  p=60/tr['bpm'];W=int(.1*R/HOP);n=tr['bars']*4;res=[]
  for part in (range(1,n//2),range(n//2,n-1)):
    acc=np.zeros(2*W+1)
    for b in part:
      c=int(round(b*p*R/HOP))
      if c+W+1<=len(env):acc+=env[c-W:c+W+1]
    i=int(acc.argmax());y0,y1,y2=acc[max(i-1,0)],acc[i],acc[min(i+1,2*W)];d=.5*(y0-y2)/(y0-2*y1+y2) if (y0-2*y1+y2)!=0 else 0
    res.append(round(((i-W+d)*HOP/R)*1000,2))
  out[tr['title']]=res;print(tr['title'],res,flush=True)
json.dump(out,open(sys.argv[2],'w'),ensure_ascii=False)
