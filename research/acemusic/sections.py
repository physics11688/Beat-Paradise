import json,sys,numpy as np,librosa
sys.path.insert(0,__import__('os').path.dirname(__file__));from tempofit import dec,R
HOP=32;game=sys.argv[1];only=set(sys.argv[3:]);out={}
for tr in json.load(open(game+'/audio/manifest.json'))['tracks']:
  if tr['title'] not in only:continue
  y=dec(game+'/audio/'+tr['file'],1500);env=librosa.onset.onset_strength(y=y,sr=R,hop_length=HOP,n_fft=512,center=True)
  p=60/tr['bpm'];W=int(.12*R/HOP);n=tr['bars']*4;rows=[]
  for s in range(0,n,8):
    acc=np.zeros(2*W+1)
    for b in range(max(s,1),min(s+8,n-1)):
      c=int(round(b*p*R/HOP))
      if c-W>=0 and c+W+1<=len(env):acc+=env[c-W:c+W+1]
    i=int(acc.argmax());pk=acc[i]/(np.median(acc)+1e-9)
    rows.append((s+4,round((i-W)*HOP/R*1000-3.2,1),round(float(pk),1)))
  out[tr['title']]=rows;print(tr['title'],tr['bpm'],rows,flush=True)
json.dump(out,open(sys.argv[2],'w'),ensure_ascii=False)
