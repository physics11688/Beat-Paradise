# Fit each song's true tempo and start: audio time of score beat b = start + b * 60 / bpm_true.
# Coarse: score note onsets vs onset envelope over a grid of tempo ratios and lags.
# Fine: fold the high-band power over the fitted beats and take the steepest attack (exact to ~0.5 ms).
import json,re,sys,glob,subprocess,numpy as np,librosa
sys.path.insert(0,'/home/user/beat-paradise/research/acemusic');from abc_score import parse
S=__import__('os').environ.get('ACE_WORK','./');R=44100;HOP=32;FH=16
def dec(f,hp=None):
  af=['-af',f'highpass=f={hp}'] if hp else []
  r=subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar',str(R)]+af+['-f','s16le','-'],capture_output=True,check=True).stdout
  return np.frombuffer(r,np.int16).astype(np.float32)/32768
def coarse(env,ft,beats,p):
  best=(-1,0,0)
  for r in np.arange(0.985,1.0151,0.0002):
    lags=np.arange(-0.09,0.0901,0.0015)
    T=(beats*p*r)[None,:]+lags[:,None]
    sc=np.interp(T,ft,env,left=0,right=0).sum(1)
    i=int(sc.argmax())
    if sc[i]>best[0]:best=(sc[i],r,lags[i],sc)
  return best
def fine(yh,beats,p,r,lag):
  n=len(yh)//FH;pw=(yh[:n*FH].reshape(n,FH)**2).mean(1);W=int(.03*R/FH);acc=np.zeros(2*W+1)
  for b in beats:
    c=int(round((lag+b*p*r)*R/FH))
    if c-W>=0 and c+W+1<=n:acc+=pw[c-W:c+W+1]
  sm=np.convolve(acc,np.hanning(9)/np.hanning(9).sum(),'same');d=np.diff(sm);lim=int(.012*R/FH)
  i=int(np.argmax(d[W-lim:W+lim]));return lag+(i-lim+.5)*FH/R+0.0005   # +0.5 ms: estimator bias (synthetic test)
def run(game,folder,tr):
  sc=parse(open(folder+'/score.abc').read())
  lead=int(m.group(1))-1 if (m:=re.search(r'-from(\d+)',tr['file'])) else 0
  p=60/tr['bpm'];on=sorted({n[0] for v in sc['voices'].values() for n in v if n[2] is not None})
  b=np.array([x/8 for x in on])-lead*4;b=b[(b>0)&(b<tr['bars']*4-.2)]
  y=dec(game+'/audio/'+tr['file'])
  env=librosa.onset.onset_strength(y=y,sr=R,hop_length=HOP,n_fft=1024,center=True);ft=np.arange(len(env))*HOP/R
  _,r,lag,_=coarse(env,ft,b,p)
  # split-half check at the fitted tempo
  h=len(b)//2;lg=np.arange(-0.03,0.0301,0.0005)
  def best(bb):return lg[int(np.interp((bb*p*r)[None,:]+lag+lg[:,None],ft,env).sum(1).argmax())]
  d1,d2=best(b[:h]),best(b[h:])
  beats=np.arange(1,tr['bars']*4-1);yh=dec(game+'/audio/'+tr['file'],2500)
  start=fine(yh,beats,p,r,lag-0.0065)   # onset-strength peaks ~6.5 ms late
  # tempo polish: attack position in each half; make both halves agree
  for _ in range(2):
    h1,h2=beats[:len(beats)//2],beats[len(beats)//2:]
    e1=fine(yh,h1,p,r,start)-start;e2=fine(yh,h2,p,r,start)-start
    c1,c2=h1.mean(),h2.mean();slope=(e2-e1)/(c2-c1)          # seconds per beat
    start+=e1-slope*c1;r+=slope/p
  e1=fine(yh,beats[:len(beats)//2],p,r,start)-start;e2=fine(yh,beats[len(beats)//2:],p,r,start)-start
  return dict(title=tr['title'],bpm=tr['bpm'],ratio=round(float(r),6),bpm_true=round(tr['bpm']/float(r),4),
              start_ms=round(start*1000,2),coarse_ms=round(lag*1000,2),half_ms=[round(d1*1000,1),round(d2*1000,1)],fine_half_ms=[round(e1*1000,2),round(e2*1000,2)])
if __name__=='__main__':
  game=sys.argv[1];man=json.load(open(game+'/audio/manifest.json'))['tracks'];out={}
  folders={json.load(open(f))['song']['title']:f.rsplit('/',1)[0] for f in glob.glob(S+'aceout/songs/*/meta.json')}
  only=set(sys.argv[3:])
  for tr in man:
    if only and tr['title'] not in only:continue
    out[tr['title']]=run(game,folders[tr['title']],tr);print(out[tr['title']],flush=True)
  json.dump(out,open(sys.argv[2],'w'),ensure_ascii=False,indent=0)
