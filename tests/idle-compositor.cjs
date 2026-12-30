'use strict';
const {chromium}=require('playwright-core'),{PNG}=require('pngjs'),assert=require('node:assert/strict'),fs=require('node:fs'),http=require('node:http'),crypto=require('node:crypto');
const server=http.createServer((req,res)=>{const f=req.url==='/baseline'?'bench-input/zero_fx.html':req.url==='/candidate'?'docs/index.html':null;if(!f){res.writeHead(404);res.end();return}res.setHeader('Content-Type','text/html; charset=utf-8');res.end(fs.readFileSync(f))});
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const summary=a=>({count:a.length,over25:a.filter(x=>x>25).length,max:Math.max(0,...a)});
async function inspect(browser,name){
 const context=await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:2,isMobile:true,hasTouch:true,serviceWorkers:'block'});
 try{
 const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));await page.route('**/*',r=>r.request().url().startsWith('http://127.0.0.1:')?r.continue():r.abort());
 const cdp=await context.newCDPSession(page);await cdp.send('Emulation.setCPUThrottlingRate',{rate:8});await cdp.send('Performance.enable');
 await page.goto('http://127.0.0.1:'+server.address().port+'/'+name,{waitUntil:'domcontentloaded'});
 await page.evaluate(()=>{window.pollCount=0;const orig=pollPads;pollPads=function(){pollCount++;return orig()};showScreen('home')});
 await wait(600);const metrics=async()=>Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map(x=>[x.name,x.value]));
 const before=await metrics(),pollBefore=await page.evaluate(()=>pollCount);
 await wait(3000);
 const after=await metrics(),idle=await page.evaluate(()=>({polls:pollCount,timer:padLoop,pcmDBOpened:!!pcmDBPromise,context:ac?.state||null}));
 idle.polls-=pollBefore;idle.taskMs=(after.TaskDuration-before.TaskDuration)*1000;idle.scriptMs=(after.ScriptDuration-before.ScriptDuration)*1000;
 if(name==='candidate'){assert.equal(idle.polls,0);assert.equal(idle.timer,0);assert.equal(idle.pcmDBOpened,false)}
 await page.evaluate(()=>{loadRecordedBacking=async st=>({buffer:ac.createBuffer(2,Math.ceil((totalBeats(st)*60/st.bpm+1)*ac.sampleRate),ac.sampleRate),source:'silent-test'});applyLevel('hard');setStage(stages.findIndex(s=>s.title==='Electric Signal'));showScreen('play');draw()});
 await page.locator('#pad').tap();
 await page.waitForFunction(()=>run&&audioAt(performance.now())>run.start+.6,{},{timeout:20000});
 const clock=await page.evaluate(async()=>{const errs=[],animations=[];for(let i=0;i<20;i++){await new Promise(r=>requestAnimationFrame(r));const g=scoreGeometry,t=document.timeline.currentTime,b=Math.max(0,Math.min(totalBeats(g.st),(audioAt(t)-run.start)/run.p)),x=new DOMMatrixReadOnly(getComputedStyle(g.strip).transform).m41,expected=g.anchor-scoreX(b,g.w)*g.glyphScale+g.tileStart*g.glyphScale;errs.push(Math.abs(x-expected)/(g.w*g.glyphScale)*run.p*1000);animations.push(!!g.motion)}return {maxMs:Math.max(...errs),medianMs:errs.sort((a,b)=>a-b)[10],animationSamples:animations.filter(Boolean).length}});
 if(name==='candidate'){assert(clock.animationSamples>0,'compositor animation never active');assert(clock.maxMs<35,'scroll/audio error exceeds 35 ms: '+clock.maxMs)}
 const crop=await page.evaluate(()=>{const r=$('score').getBoundingClientRect();return {x:r.x+Math.min(60,r.width/4),y:r.y+8,w:r.width-Math.min(60,r.width/4)-6,h:r.height-16,vw:innerWidth,vh:innerHeight}});
 const frames=[];cdp.on('Page.screencastFrame',e=>{cdp.send('Page.screencastFrameAck',{sessionId:e.sessionId}).catch(()=>{});frames.push({t:e.metadata.timestamp*1000,data:e.data})});
 await cdp.send('Page.startScreencast',{format:'png',maxWidth:390,maxHeight:844,everyNthFrame:1});
 await wait(400);
 const stall=await page.evaluate(()=>{const begin=Date.now(),p=performance.now();while(performance.now()-p<180){}return {begin,end:Date.now()}});
 await wait(300);await cdp.send('Page.stopScreencast');
 const hashes=[];for(const f of frames){if(!(f.t>=stall.begin+16&&f.t<stall.end-8))continue;const png=PNG.sync.read(Buffer.from(f.data,'base64')),sx=png.width/crop.vw,sy=png.height/crop.vh,x=Math.max(0,Math.floor(crop.x*sx)),y=Math.max(0,Math.floor(crop.y*sy)),w=Math.min(png.width-x,Math.floor(crop.w*sx)),h=Math.min(png.height-y,Math.floor(crop.h*sy));assert(w>0&&h>0,'invalid notation crop');const hash=crypto.createHash('sha256');for(let j=y;j<y+h;j++)hash.update(png.data.subarray((j*png.width+x)*4,(j*png.width+x+w)*4));hashes.push({t:f.t-stall.begin,hash:hash.digest('hex')})}
 const visible={stallMs:stall.end-stall.begin,framesDuring:hashes.length,distinctScoreFrames:new Set(hashes.map(x=>x.hash)).size,screencastFrames:frames.length,times:hashes.map(x=>x.t)};
 // Separate natural no-input playback: compare actual changing score images
 // with a completely independent rAF callback stream and game JS wake count.
 frames.length=0;
 await cdp.send('Page.startScreencast',{format:'png',maxWidth:195,maxHeight:422,everyNthFrame:1});
 await wait(250);
 const natural=await page.evaluate(async()=>{
   const duration=15000,start=Date.now(),p=performance.now(),gaps=new Float64Array(5000);
   const initialAnimation=scoreGeometry.motion?.animation,full=!!scoreGeometry.pool.full;let running=true,count=0,last=0,rafId=0,gameWake=0;const originalFrame=frame;frame=function(...a){gameWake++;return originalFrame(...a)};
   const probe=()=>{if(!running)return;const t=performance.now();if(last&&count<gaps.length)gaps[count++]=t-last;last=t;rafId=requestAnimationFrame(probe)};rafId=requestAnimationFrame(probe);
   await new Promise(r=>setTimeout(r,duration));running=false;cancelAnimationFrame(rafId);
   const end=Date.now(),elapsed=performance.now()-p,now=audioAt(performance.now()),cutoff=(now-run.offset-run.maxCorrection-run.start-run.window-.045-.075)/run.p;
   const late=run.targets.filter(n=>n.timeBeat<cutoff&&n.state!==2).length;
   if(full&&initialAnimation!==scoreGeometry.motion?.animation)throw Error('Full strip restarted its animation during playback');return {full,singleAnimation:initialAnimation===scoreGeometry.motion?.animation,start,end,elapsed,gameWake,gaps:Array.from(gaps.subarray(0,count)),missed:run.targets.filter(n=>n.state===2).length,lateMisses:late,points:run.points,extra:run.extra};
 });
 await cdp.send('Page.stopScreencast');
 const changed=[];let priorHash=null,frameCount=0;for(const f of frames){if(f.t<natural.start+30||f.t>natural.end-30)continue;frameCount++;const png=PNG.sync.read(Buffer.from(f.data,'base64')),sx=png.width/crop.vw,sy=png.height/crop.vh,x=Math.max(0,Math.floor(crop.x*sx)),y=Math.max(0,Math.floor(crop.y*sy)),w=Math.min(png.width-x,Math.floor(crop.w*sx)),h=Math.min(png.height-y,Math.floor(crop.h*sy));assert(w>0&&h>0);const hash=crypto.createHash('sha256');for(let j=y;j<y+h;j++)hash.update(png.data.subarray((j*png.width+x)*4,(j*png.width+x+w)*4));const digest=hash.digest('hex');if(digest!==priorHash){changed.push(f.t);priorHash=digest}}
 const visibleGaps=changed.slice(1).map((t,i)=>t-changed[i]);
 const naturalSummary={full:natural.full,singleAnimation:natural.singleAnimation,elapsed: natural.elapsed,gameWake:natural.gameWake,callback:summary(natural.gaps),captureFrames:frameCount,distinctChanges:changed.length,visible:summary(visibleGaps),missed:natural.missed,lateMisses:natural.lateMisses,points:natural.points,extra:natural.extra};
 assert.equal(natural.lateMisses,0);assert.equal(natural.points,0);assert.equal(natural.extra,0);assert(natural.gaps.length>500);assert(changed.length>300,'insufficient captured score images');
 if(name==='candidate')assert(natural.gameWake<natural.gaps.length*.9,'idle JS wakes were not reduced');
 // Test natural tail after the result/stop transition, including a subsequent start.
 await page.evaluate(()=>{const t=ac.currentTime;synthTone(ac,master,add,t,72,.01,.8);sources=sources.filter(n=>n!==sources.at(-1));stop();showScreen('home')});
 await wait(220);
 const duringTail=await page.evaluate(()=>ac.state);
 await wait(1400);
 const stopped=await page.evaluate(()=>({state:ac.state,live:typeof activeSoundNodes==='undefined'?null:activeSoundNodes.size,padTimer:padLoop}));
 if(name==='candidate'){assert.equal(duringTail,'running','tail interrupted');assert.equal(stopped.state,'suspended','context never suspended');assert.equal(stopped.live,0);assert.equal(stopped.padTimer,0)}
 await page.evaluate(()=>{showScreen('play');draw()});await page.locator('#pad').tap();await page.waitForFunction(()=>run&&ac.state==='running',{},{timeout:20000});
 await page.evaluate(()=>{stop();showScreen('settings')});if(name==='candidate')await page.waitForFunction(()=>ac.state==='suspended',{},{timeout:8000});
 await page.evaluate(()=>beginAudioTest('direct'));await page.waitForFunction(()=>testing&&ac.state==='running',{},{timeout:8000});await page.evaluate(()=>{endAudioTest();showScreen('home')});if(name==='candidate')await page.waitForFunction(()=>ac.state==='suspended',{},{timeout:8000});
 assert.deepEqual(errors,[]);
 return {name,idle,clock,visible,natural:naturalSummary,duringTail,stopped,resumeWorks:true};
 }finally{await context.close()}
}
(async()=>{await new Promise(r=>server.listen(0,'127.0.0.1',r));const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--mute-audio','--autoplay-policy=no-user-gesture-required']});try{for(const name of ['baseline','candidate']){const result=await inspect(browser,name);console.log('IDLE_MOTION '+JSON.stringify(result));fs.writeFileSync('idle-motion-'+name+'.json',JSON.stringify(result,null,2))}}finally{await browser.close();server.close()}})().catch(e=>{console.error(e);server.close();process.exitCode=1});