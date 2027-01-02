S='/tmp/claude-0/s/253809710104/scratchpad';import os,re
h=open(S+'/game-cut/climax/index.html',encoding='utf-8').read()
def rep(a,b,n=1):
    global h
    assert h.count(a)==n,(a[:70],h.count(a));h=h.replace(a,b)
rep("P='climax:'","P='stars:'")
rep("<title>試遊版 カットイン · ","<title>試遊版 ずっと★ · ")
# whole-song state instead of the climax's
rep("function climaxApproach(b){const z=$('cxNote'),x=run.cx,","function climaxApproach(b){const z=$('cxNote'),x=run.st,")
rep("function climaxNoteBurst(p){const z=$('cxNote'),x=run.cx;","function climaxNoteBurst(p){const z=$('cxNote'),x=run.st;")
rep("if(x.phase==='party'){climaxNoteBurst(p);climaxPulse();return}","if(x.phase==='party'){climaxPulse();return}")
rep("function climaxHit(n,p){const r=run,x=r&&r.cx;if(!x)return;","function climaxHit(n,p){const r=run;if(r&&r.st)climaxNoteBurst(p);const x=r&&r.cx;if(!x)return;")
rep("if(x.phase==='party')climaxApproach(b)}","}")
rep("function climaxTick(b){","function starsTick(b){const r=run;if(!r||b<0)return;if(!r.st){const sc=$('score');if(!sc)return;r.st={i:-1,sbox:sc.getBoundingClientRect()};climaxNote()}const z=$('cxNote');if(z.hidden)z.hidden=false;if(z.classList.contains('cxWait'))z.classList.remove('cxWait');climaxApproach(b)}\nfunction climaxTick(b){")
rep("climaxTick(b);","climaxTick(b);starsTick(b);")
# no pink timing bar
rep("</head>","<style>#playhead{opacity:0!important}</style></head>")
# cleanup when a run stops
os.makedirs(S+'/game-cut/stars',exist_ok=True)
open(S+'/game-cut/stars/index.html','w',encoding='utf-8').write(h)
open(S+'/chk2.js','w').write('\n;\n'.join(x for x in re.findall(r'<script>(.*?)</script>',h,re.S)))
print('stars ok')
