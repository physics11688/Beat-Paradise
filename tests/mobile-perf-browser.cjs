'use strict';
// Fixed versions; never edits main or fetches accompaniment audio.
// Usage: node tests/mobile-perf-browser.cjs
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const configs = process.env.BENCH_REVERSE==='1'?['raster','zero_fx']:['zero_fx','raster'];
const dir = path.resolve('bench-input');
const measureMs = Number(process.env.BENCH_MS || 18000);
const trials = Number(process.env.BENCH_TRIALS || 3);
const rate = Number(process.env.BENCH_CPU || 4);
const q = (a, n) => { if (!a.length) return null; const sorted = a.slice().sort((x,y)=>x-y); return sorted[Math.max(0,Math.ceil(sorted.length*n)-1)]; };
const round = n => Number.isFinite(n) ? Math.round(n*100)/100 : null;
const summarize = a => ({ count:a.length, p50:round(q(a,.50)), p95:round(q(a,.95)), p99:round(q(a,.99)), max:round(q(a,1)), sum:round(a.reduce((x,y)=>x+y,0)) });
const server = http.createServer((req,res)=>{
  const m = /^\/(zero_fx|raster)\/index\.html$/.exec(req.url);
  if (!m) {res.writeHead(404);res.end();return;}
  res.writeHead(200, {'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'});
  res.end(fs.readFileSync(path.join(dir,m[1]+'.html')));
});
const metricMap = r => Object.fromEntries(r.metrics.map(x=>[x.name,x.value]));
async function auditRaster(browser,port){
 for(const viewport of [{width:390,height:844,dpr:2},{width:390,height:844,dpr:3},{width:430,height:932,dpr:3}]){
  const context=await browser.newContext({viewport:{width:viewport.width,height:viewport.height},deviceScaleFactor:viewport.dpr,isMobile:true,hasTouch:true,serviceWorkers:'block'});
  const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));await page.route('**/*',r=>r.request().url().startsWith('http://127.0.0.1:')?r.continue():r.abort());
  try{
   await page.goto('http://127.0.0.1:'+port+'/raster/index.html',{waitUntil:'domcontentloaded'});
   const result=await page.evaluate(async()=>{
    applyLevel('hard');setStage(stages.findIndex(s=>s.title==='Electric Signal'));showScreen('play');draw();
    const beats=[0,3.75,8.25,15.5,32.25,63.75,96.5,127.5,158.5];
    const capture=()=>{const rect=$('score').getBoundingClientRect();return [...scoreMarks].map(([beat,m])=>{const rr=m.head.getBoundingClientRect();return {beat,x:rr.x-rect.x,y:rr.y-rect.y,w:rr.width,h:rr.height}}).filter(n=>n.x+n.w/2>=1&&n.x+n.w/2<=rect.width-1).sort((a,b)=>a.beat-b.beat)};
    const before=beats.map(beat=>{scoreViewBeat=beat;positionScore();return capture()});
    const start=performance.now();await prepareScoreRaster(scorePool,generation);const prep=performance.now()-start;
    if(!scorePool.raster){const pool=scorePool,dpr=window.devicePixelRatio,total=scoreX(totalBeats(pool.st),pool.w)+Math.max(800,pool.width/pool.glyphScale),estimatedBytes=Math.ceil(total*pool.glyphScale*dpr)*Math.ceil(SCORE_HEIGHT*dpr)*4;return {fallback:true,estimatedBytes,raster:false,prep}}
    const {element,tiles,bytes}=scorePool.raster;
    let pixels=0;for(const c of scorePool.raster.canvases){const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;for(let i=3;i<d.length;i+=4)if(d[i])pixels++}
    draw();let max=0,compared=0;
    for(let i=0;i<beats.length;i++){scoreViewBeat=beats[i];positionScore();const after=capture();if(after.length!==before[i].length)throw Error('note count mismatch');
     for(let j=0;j<after.length;j++){if(after[j].beat!==before[i][j].beat)throw Error('note beat mismatch');for(const key of ['x','y','w','h'])max=Math.max(max,Math.abs(after[j][key]-before[i][j][key]));compared++}
    }
    scoreViewBeat=0;positionScore();const [beat,refs]=scoreMarks.entries().next().value;
    const beforeOpacity=getComputedStyle(refs.head).opacity;mark({beat,state:1,error:0},false);
    const afterOpacity=getComputedStyle(refs.head).opacity;if(refs.err.textContent!=='◎')throw Error('mark missing');
    return {tiles,bytes,prep,pixels,compared,max,beforeOpacity,afterOpacity,raster:!!scoreGeometry.raster,connected:element.children.length,maxConnected:Math.ceil(scoreGeometry.width/scorePool.raster.tileCss)+3};
   });
   if(result.fallback){assert(result.estimatedBytes>64*1024*1024,'unexpected raster fallback '+JSON.stringify(result));console.log('VISUAL_FALLBACK '+JSON.stringify({viewport,...result}));continue}assert(result.raster);assert(result.connected<=result.maxConnected);assert(result.connected<result.tiles);assert(result.pixels>0);assert(result.tiles>1);assert(result.bytes<=64*1024*1024);assert(result.max<.05);assert.equal(result.beforeOpacity,'0');assert.equal(result.afterOpacity,'1');
   assert.equal(errors.length,0,errors.join('; '));console.log('VISUAL '+JSON.stringify({viewport,...result}));
   await page.locator('#score').screenshot({path:'score-raster-'+viewport.dpr+'.png'});
  }finally{await context.close()}
 }
}
async function main() {
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const browser = await chromium.launch({executablePath:process.env.CHROME_BIN || undefined, headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--mute-audio','--autoplay-policy=no-user-gesture-required']});
 console.log('Browser:',browser.version(),'CPU throttle:',rate,'duration:',measureMs,'repeats:',trials);
 const results=[];
 try {
  await auditRaster(browser,server.address().port);
  for (let attempt=0;attempt<trials;attempt++) {
   // Rotate order: each build runs once in each position.
   for (let i=0;i<configs.length;i++) {
    const name=configs[(i+attempt)%configs.length];
    const context=await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:2,isMobile:true,hasTouch:true,serviceWorkers:'block',reducedMotion:'no-preference'});
    const page=await context.newPage();
    const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.route('**/*',r=>r.request().url().startsWith('http://127.0.0.1:')?r.continue():r.abort());
    const cdp=await context.newCDPSession(page);
    await cdp.send('Emulation.setCPUThrottlingRate',{rate});
    await cdp.send('Performance.enable');
    try{
     await page.goto('http://127.0.0.1:'+server.address().port+'/'+name+'/index.html',{waitUntil:'domcontentloaded'});
     const setup=await page.evaluate(()=>{
      // Silent, predecoded two-channel accompaniment; otherwise run the real app.
      loadRecordedBacking=async st=>({buffer:ac.createBuffer(2,Math.ceil((totalBeats(st)*60/st.bpm+1)*ac.sampleRate),ac.sampleRate),source:'benchmark-silence'});
      applyLevel('hard');
      const idx=stages.findIndex(s=>s.title==='Electric Signal');
      if(idx<0)throw Error('benchmark chart missing');
      const m=window.__bench={on:false,frame:[],gap:[],scroll:[],hit:[],arrival:[],probe:[],mount:[],draw:[],last:0,lastHit:0,lastMount:0,longGaps:[],rasterFrames:0,polls:0,events:0};
      const origDraw=draw;draw=function(...a){const t=performance.now(),out=origDraw(...a);m.draw.push(performance.now()-t);return out;};
      setStage(idx);showScreen('play');draw();
      const origFrame=frame;frame=function(){if(!m.on)return origFrame(); const t=performance.now();if(scoreGeometry?.raster)m.rasterFrames++;if(m.last){const gap=t-m.last;m.gap.push(gap);if(gap>25)m.longGaps.push({gap,at:t-m.measureStart,priorFrame:m.frame.at(-1),hitAge:m.lastHit?t-m.lastHit:null,mountAge:m.lastMount?t-m.lastMount:null});}m.last=t;const out=origFrame();m.frame.push(performance.now()-t);return out;};
      const origScroll=scrollScore;scrollScore=function(...a){if(!m.on)return origScroll(...a);const t=performance.now(),first=scoreGeometry?.first,last=scoreGeometry?.last,out=origScroll(...a),dt=performance.now()-t;m.scroll.push(dt);if(first!==scoreGeometry?.first||last!==scoreGeometry?.last){m.mount.push(dt);m.lastMount=performance.now();}return out;};
      const origHit=hit;hit=function(...a){if(!m.on)return origHit(...a);const t=performance.now(),out=origHit(...a);m.hit.push(performance.now()-t);m.lastHit=performance.now();return out;};
      const origPoll=pollPads;pollPads=function(){if(m.on)m.polls++;return origPoll();};
      return {title:stages[idx].title,bpm:stages[idx].bpm,bars:stages[idx].bars.length,targets:notesFor(stages[idx]).length,svg:document.getElementById('scoreStrip').querySelectorAll('*').length,draws:m.draw.slice(),latencyPriority:typeof latencyPriority==='undefined'?null:latencyPriority};
     });
     await page.locator('#pad').tap();
     await page.waitForFunction(()=>!!run&&!!ac,{},{timeout:20000});
     await page.waitForFunction(()=>run&&audioAt(performance.now())>=run.start+.05,{},{timeout:20000});
     const before=metricMap(await cdp.send('Performance.getMetrics'));
     const domBefore=await cdp.send('Memory.getDOMCounters');
     const data=await page.evaluate(async ms=>{
      const m=window.__bench,r=run,start=performance.now(),audioStart=audioAt(start),end=start+ms;
      const due=r.targets.map(n=>start+(r.start+n.timeBeat*r.p+r.offset+correction('touch')/1000-audioStart)*1000).filter(t=>t>=start+30&&t<=end-100);
      m.measureStart=start;m.on=true;
      let nextProbe=start+29,probeTimer;const probe=()=>{const now=performance.now();while(nextProbe<=now&&nextProbe<end){m.probe.push(now-nextProbe);nextProbe+=29}if(nextProbe<end)probeTimer=setTimeout(probe,Math.max(0,nextProbe-performance.now()))};probeTimer=setTimeout(probe,29);
      // Schedule at identical chart timings. Use intended event timestamp so delivery
      // slippage is measured separately from the game's correction/math.
      const tasks=due.map(t=>setTimeout(()=>{if(run!==r)return;m.events++;m.arrival.push(Math.max(0,performance.now()-t));hit('touch',t)},Math.max(0,t-performance.now())));
      await new Promise(resolve=>setTimeout(resolve,Math.max(0,end-performance.now())));
      m.on=false;clearTimeout(probeTimer);for(const timer of tasks)clearTimeout(timer);
      return {completed:run!==r,rasterFrames:m.rasterFrames,tiled:!!scoreGeometry.raster,tileCount:scoreGeometry.raster?.tiles||0,marks:scoreMarks.size,frame:m.frame,gap:m.gap,longGaps:m.longGaps,scroll:m.scroll,hit:m.hit,arrival:m.arrival,probe:m.probe,mount:m.mount,draw:m.draw,pool:{entries:scoreGeometry.pool.entries.size??scoreGeometry.pool.entries.length,peak:scoreGeometry.pool.peakEntries??scoreGeometry.pool.entries.length,idle:scoreGeometry.pool.idle??0,fallback:scoreGeometry.pool.fallback??0,builds:scoreGeometry.pool.builds??scoreGeometry.pool.entries.length},polls:m.polls,events:m.events,expected:due.length,elapsed:performance.now()-start,done:r.done,points:r.points,extra:r.extra,svg:document.getElementById('scoreStrip').querySelectorAll('*').length};
     },measureMs);
     const after=metricMap(await cdp.send('Performance.getMetrics'));
     const domAfter=await cdp.send('Memory.getDOMCounters');
     assert.equal(errors.length,0,name+': '+errors.join('; '));
     assert(data.gap.length>100,'insufficient frames: '+name);
     assert.equal(data.events,data.expected,'missing simulated inputs: '+name);assert.equal(data.points,data.events*1000,'score mismatch: '+name);assert.equal(data.extra,0);assert.equal(data.completed,true,'full song did not complete: '+name);if(name==='raster'){assert(data.rasterFrames>data.frame.length*.95,'raster not active during gameplay');}
     const elapsed=data.elapsed, over25=data.gap.filter(x=>x>25).length;
     const result={name,attempt:attempt+1,setup,completed:data.completed,rasterFrames:data.rasterFrames,tiled:data.tiled,tileCount:data.tileCount,marks:data.marks,elapsed:round(elapsed),frame:summarize(data.frame),gap:summarize(data.gap),scroll:summarize(data.scroll),hit:summarize(data.hit),delivery:summarize(data.arrival),probe:summarize(data.probe),mount:summarize(data.mount),draw:summarize(data.draw),pool:data.pool,domBefore,domAfter,over25,longGaps:data.longGaps,over25PerSecond:round(over25*1000/elapsed),over50:data.gap.filter(x=>x>50).length,polls:data.polls,expected:data.expected,events:data.events,done:data.done,points:data.points,extra:data.extra,svgEnd:data.svg};
     for (const k of ['TaskDuration','ScriptDuration','LayoutDuration','RecalcStyleDuration','LayoutCount','RecalcStyleCount'])result[k]=round((after[k]-before[k])*(k.endsWith('Duration')?1000:1));
     results.push(result);console.log('TRIAL '+JSON.stringify(result));
    }finally{await context.close()}
   }
  }
  const median=(name,f)=>{const a=results.filter(x=>x.name===name).map(f).filter(Number.isFinite).sort((x,y)=>x-y);return a.length?round((a[Math.floor((a.length-1)/2)]+a[Math.ceil((a.length-1)/2)])/2):null};
  const summary=configs.map(name=>({name,runs:results.filter(x=>x.name===name).length,zeroRuns:results.filter(x=>x.name===name&&x.over25===0).length,totalOver25:results.filter(x=>x.name===name).reduce((a,x)=>a+x.over25,0),over25:median(name,x=>x.over25),over25PerSecond:median(name,x=>x.over25PerSecond),over50:median(name,x=>x.over50),frameP95:median(name,x=>x.frame.p95),gapP95:median(name,x=>x.gap.p95),gapP99:median(name,x=>x.gap.p99),scrollP95:median(name,x=>x.scroll.p95),hitP95:median(name,x=>x.hit.p95),deliveryP95:median(name,x=>x.delivery.p95),probeP95:median(name,x=>x.probe.p95),probeP99:median(name,x=>x.probe.p99),mountMax:median(name,x=>x.mount.max),scrollMax:median(name,x=>x.scroll.max),drawMax:median(name,x=>x.draw.max),initialDrawMs:median(name,x=>x.setup.draws.reduce((a,b)=>a+b,0)),domNodes:median(name,x=>x.domAfter.nodes),poolPeak:median(name,x=>x.pool.peak),poolEnd:median(name,x=>x.pool.entries),idleBuilds:median(name,x=>x.pool.idle),fallbackBuilds:median(name,x=>x.pool.fallback),taskMs:median(name,x=>x.TaskDuration),layoutMs:median(name,x=>x.LayoutDuration),styleMs:median(name,x=>x.RecalcStyleDuration),polls:median(name,x=>x.polls),events:median(name,x=>x.events),svgInitial:median(name,x=>x.setup.svg)}));
  fs.writeFileSync('mobile-perf-results.json',JSON.stringify({browser:browser.version(),rate,measureMs,results,summary},null,2));
  console.log('SUMMARY '+JSON.stringify(summary));
 } finally {await browser.close();server.close();}
}
main().catch(e=>{console.error(e);server.close();process.exitCode=1;});
