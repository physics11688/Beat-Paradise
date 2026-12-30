'use strict';
// Fixed versions; never edits main or fetches accompaniment audio.
// Usage: node tests/mobile-perf-browser.cjs
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const configs = ['zero_fx'];
const dir = path.resolve('bench-input');
const measureMs = Number(process.env.BENCH_MS || 18000);
const trials = Number(process.env.BENCH_TRIALS || 3);
const rate = Number(process.env.BENCH_CPU || 4);
const q = (a, n) => { if (!a.length) return null; const sorted = a.slice().sort((x,y)=>x-y); return sorted[Math.max(0,Math.ceil(sorted.length*n)-1)]; };
const round = n => Number.isFinite(n) ? Math.round(n*100)/100 : null;
const summarize = a => ({ count:a.length, p50:round(q(a,.50)), p95:round(q(a,.95)), p99:round(q(a,.99)), max:round(q(a,1)), sum:round(a.reduce((x,y)=>x+y,0)) });
const server = http.createServer((req,res)=>{
  const m = /^\/(zero_fx|tiled)\/index\.html$/.exec(req.url);
  if (!m) {res.writeHead(404);res.end();return;}
  res.writeHead(200, {'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'});
  res.end(fs.readFileSync(path.join(dir,m[1]+'.html')));
});
const metricMap = r => Object.fromEntries(r.metrics.map(x=>[x.name,x.value]));
async function auditTiles(browser,port){
 const context=await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:2,isMobile:true,hasTouch:true,serviceWorkers:'block'});
 const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));await page.route('**/*',r=>r.request().url().startsWith('http://127.0.0.1:')?r.continue():r.abort());
 try{
  await page.goto('http://127.0.0.1:'+port+'/tiled/index.html',{waitUntil:'domcontentloaded'});
  await page.evaluate(()=>{applyLevel('hard');setStage(stages.findIndex(s=>s.title==='Electric Signal'));showScreen('play');});
  let max=0,count=0,tiles=0;
  for(const beat of [0,3.75,8.25,15.5,32.25,63.75,96.5,127.5,158.5]){
   const values=[];
   for(const mode of [false,true]){
    const v=await page.evaluate(({mode,beat})=>{
     draw(false,mode);scoreViewBeat=beat;positionScore();const rect=$('score').getBoundingClientRect();
     const notes=[...scoreMarks].map(([beat,m])=>{const rr=m.head.getBoundingClientRect();return {beat,x:rr.x-rect.x,y:rr.y-rect.y,w:rr.width,h:rr.height}}).filter(n=>n.x+n.w/2>=1&&n.x+n.w/2<=rect.width-1).sort((a,b)=>a.beat-b.beat);
     return {notes,tiled:scoreGeometry.tiled,tiles:scoreGeometry.tileCount,head:scoreGeometry.headX,width:rect.width,marks:scoreMarks.size};
    },{mode,beat});values.push(v);
    if([0,15.5,63.75,158.5].includes(beat))await page.locator('#score').screenshot({path:'score-'+beat+'-'+mode+'.png'});
   }
   const [a,c]=values;assert.equal(c.tiled,true);assert.equal(a.notes.length,c.notes.length,'visible note count mismatch at '+beat);
   for(let i=0;i<a.notes.length;i++){const n=a.notes[i],k=c.notes[i];assert.equal(n.beat,k.beat);for(const key of ['x','y','w','h'])max=Math.max(max,Math.abs(n[key]-k[key]));count++}
   tiles=c.tiles;assert.equal(a.head,c.head);
  }
  assert(max<.05,'visual geometry mismatch '+max);assert.equal(errors.length,0,errors.join('; '));console.log('VISUAL '+JSON.stringify({visibleNotesCompared:count,maxCssPixelDiff:max,tiles}));
 }finally{await context.close()}
}
async function main() {
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const browser = await chromium.launch({executablePath:process.env.CHROME_BIN || undefined, headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--mute-audio','--autoplay-policy=no-user-gesture-required']});
 console.log('Browser:',browser.version(),'CPU throttle:',rate,'duration:',measureMs,'repeats:',trials);
 const results=[];
 try {
  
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
      const m=window.__bench={on:false,frame:[],gap:[],scroll:[],hit:[],arrival:[],probe:[],mount:[],draw:[],last:0,lastHit:0,lastMount:0,longGaps:[],polls:0,events:0};
      const origDraw=draw;draw=function(...a){const t=performance.now(),out=origDraw(...a);m.draw.push(performance.now()-t);return out;};
      setStage(idx);showScreen('play');draw();
      const origFrame=frame;frame=function(){if(!m.on)return origFrame(); const t=performance.now();if(m.last){const gap=t-m.last;m.gap.push(gap);if(gap>25)m.longGaps.push({gap,at:t-m.measureStart,priorFrame:m.frame.at(-1),hitAge:m.lastHit?t-m.lastHit:null,mountAge:m.lastMount?t-m.lastMount:null});}m.last=t;const out=origFrame();m.frame.push(performance.now()-t);return out;};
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
     await cdp.send('Tracing.start',{categories:'devtools.timeline,disabled-by-default-devtools.timeline.frame,blink.user_timing,cc,gpu,toplevel',transferMode:'ReturnAsStream'});
     const data=await page.evaluate(async ms=>{
      const m=window.__bench,r=run,start=performance.now(),audioStart=audioAt(start),end=start+ms;
      const due=r.targets.map(n=>start+(r.start+n.timeBeat*r.p+r.offset+correction('touch')/1000-audioStart)*1000).filter(t=>t>=start+30&&t<=end-100);
      m.measureStart=start;performance.mark('BP_BENCH_START');m.on=true;
      let nextProbe=start+29,probeTimer;const probe=()=>{const now=performance.now();while(nextProbe<=now&&nextProbe<end){m.probe.push(now-nextProbe);nextProbe+=29}if(nextProbe<end)probeTimer=setTimeout(probe,Math.max(0,nextProbe-performance.now()))};probeTimer=setTimeout(probe,29);
      // Schedule at identical chart timings. Use intended event timestamp so delivery
      // slippage is measured separately from the game's correction/math.
      const tasks=due.map(t=>setTimeout(()=>{if(run!==r)return;m.events++;m.arrival.push(Math.max(0,performance.now()-t));hit('touch',t)},Math.max(0,t-performance.now())));
      await new Promise(resolve=>setTimeout(resolve,Math.max(0,end-performance.now())));
      m.on=false;clearTimeout(probeTimer);for(const timer of tasks)clearTimeout(timer);
      return {completed:run!==r,tiled:!!scoreGeometry.tiled,tileCount:scoreGeometry.tileCount||0,marks:scoreMarks.size,frame:m.frame,gap:m.gap,longGaps:m.longGaps,scroll:m.scroll,hit:m.hit,arrival:m.arrival,probe:m.probe,mount:m.mount,draw:m.draw,pool:{entries:scoreGeometry.pool.entries.size??scoreGeometry.pool.entries.length,peak:scoreGeometry.pool.peakEntries??scoreGeometry.pool.entries.length,idle:scoreGeometry.pool.idle??0,fallback:scoreGeometry.pool.fallback??0,builds:scoreGeometry.pool.builds??scoreGeometry.pool.entries.length},polls:m.polls,events:m.events,expected:due.length,elapsed:performance.now()-start,done:r.done,points:r.points,extra:r.extra,svg:document.getElementById('scoreStrip').querySelectorAll('*').length};
     },measureMs);
     const traceEnd=new Promise(resolve=>cdp.once('Tracing.tracingComplete',resolve));await cdp.send('Tracing.end');const {stream}=await traceEnd;
     const chunks=[];for(;;){const part=await cdp.send('IO.read',{handle:stream,size:1024*1024});chunks.push(part.base64Encoded?Buffer.from(part.data,'base64'):Buffer.from(part.data));if(part.eof)break}await cdp.send('IO.close',{handle:stream});
     const json=JSON.parse(Buffer.concat(chunks).toString('utf8')),events=json.traceEvents;
     const anchor=events.find(e=>e.name==='BP_BENCH_START'&&e.cat?.includes('blink.user_timing'));
     if(!anchor)throw Error('trace clock anchor missing');
     const names=new Map(events.filter(e=>e.ph==='M'&&e.name==='thread_name').map(e=>[e.pid+':'+e.tid,e.args?.name||'']));
     const relevant=events.filter(e=>e.ph==='X'&&e.dur>=300&&/Task|Frame|Paint|Raster|Layout|Commit|Composite|GC|Animation|Draw|Activate|Style|Image|Update/.test(e.name));
     const evidence=data.longGaps.map(g=>{const end=anchor.ts+g.at*1000,start=end-g.gap*1000;return {...g,events:relevant.filter(e=>e.ts<end&&e.ts+e.dur>start).map(e=>({name:e.name,thread:names.get(e.pid+':'+e.tid)||e.pid+':'+e.tid,offset:round((e.ts-start)/1000),dur:round(e.dur/1000),overlap:round((Math.min(end,e.ts+e.dur)-Math.max(start,e.ts))/1000)})).sort((a,b)=>b.overlap-a.overlap).slice(0,25)}});
     fs.writeFileSync('mobile-perf-gap-trace.json',JSON.stringify({eventCount:events.length,anchor:anchor.ts,gaps:evidence},null,2));console.log('TRACE '+JSON.stringify({eventCount:events.length,gaps:evidence.slice(0,12)}));
     const after=metricMap(await cdp.send('Performance.getMetrics'));
     const domAfter=await cdp.send('Memory.getDOMCounters');
     assert.equal(errors.length,0,name+': '+errors.join('; '));
     assert(data.gap.length>100,'insufficient frames: '+name);
     assert.equal(data.events,data.expected,'missing simulated inputs: '+name);assert.equal(data.points,data.events*1000,'score mismatch: '+name);assert.equal(data.extra,0);assert.equal(data.completed,true,'full song did not complete: '+name);if(name==='tiled'){assert.equal(data.tiled,true);assert.equal(data.mount.length,0,'unexpected tile mount during play');}
     const elapsed=data.elapsed, over25=data.gap.filter(x=>x>25).length;
     const result={name,attempt:attempt+1,setup,completed:data.completed,tiled:data.tiled,tileCount:data.tileCount,marks:data.marks,elapsed:round(elapsed),frame:summarize(data.frame),gap:summarize(data.gap),scroll:summarize(data.scroll),hit:summarize(data.hit),delivery:summarize(data.arrival),probe:summarize(data.probe),mount:summarize(data.mount),draw:summarize(data.draw),pool:data.pool,domBefore,domAfter,over25,longGaps:data.longGaps,over25PerSecond:round(over25*1000/elapsed),over50:data.gap.filter(x=>x>50).length,polls:data.polls,expected:data.expected,events:data.events,done:data.done,points:data.points,extra:data.extra,svgEnd:data.svg};
     for (const k of ['TaskDuration','ScriptDuration','LayoutDuration','RecalcStyleDuration','LayoutCount','RecalcStyleCount'])result[k]=round((after[k]-before[k])*(k.endsWith('Duration')?1000:1));
     results.push(result);console.log('TRIAL '+JSON.stringify(result));
    }finally{await context.close()}
   }
  }
  // Empty-page rAF control, same Chromium and throttling; independent of audio, DOM and game code.
  const idleContext=await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:2,isMobile:true});try{
   const idle=await idleContext.newPage();const cdp=await idleContext.newCDPSession(idle);await cdp.send('Emulation.setCPUThrottlingRate',{rate});
   const gaps=await idle.evaluate(async ms=>{const gaps=[];let last=0;const start=performance.now();await new Promise(resolve=>{const frame=()=>{const t=performance.now();if(last)gaps.push(t-last);last=t;if(t-start>=ms)resolve();else requestAnimationFrame(frame)};requestAnimationFrame(frame)});return gaps},measureMs);
   const summary={count:gaps.length,over25:gaps.filter(x=>x>25).length,over50:gaps.filter(x=>x>50).length,gap:summarize(gaps)};console.log('IDLE '+JSON.stringify(summary));fs.writeFileSync('mobile-perf-idle.json',JSON.stringify(summary,null,2))
  }finally{await idleContext.close()}
  const median=(name,f)=>{const a=results.filter(x=>x.name===name).map(f).filter(Number.isFinite).sort((x,y)=>x-y);return a.length?round((a[Math.floor((a.length-1)/2)]+a[Math.ceil((a.length-1)/2)])/2):null};
  const summary=configs.map(name=>({name,runs:results.filter(x=>x.name===name).length,zeroRuns:results.filter(x=>x.name===name&&x.over25===0).length,totalOver25:results.filter(x=>x.name===name).reduce((a,x)=>a+x.over25,0),over25:median(name,x=>x.over25),over25PerSecond:median(name,x=>x.over25PerSecond),over50:median(name,x=>x.over50),frameP95:median(name,x=>x.frame.p95),gapP95:median(name,x=>x.gap.p95),gapP99:median(name,x=>x.gap.p99),scrollP95:median(name,x=>x.scroll.p95),hitP95:median(name,x=>x.hit.p95),deliveryP95:median(name,x=>x.delivery.p95),probeP95:median(name,x=>x.probe.p95),probeP99:median(name,x=>x.probe.p99),mountMax:median(name,x=>x.mount.max),scrollMax:median(name,x=>x.scroll.max),drawMax:median(name,x=>x.draw.max),initialDrawMs:median(name,x=>x.setup.draws.reduce((a,b)=>a+b,0)),domNodes:median(name,x=>x.domAfter.nodes),poolPeak:median(name,x=>x.pool.peak),poolEnd:median(name,x=>x.pool.entries),idleBuilds:median(name,x=>x.pool.idle),fallbackBuilds:median(name,x=>x.pool.fallback),taskMs:median(name,x=>x.TaskDuration),layoutMs:median(name,x=>x.LayoutDuration),styleMs:median(name,x=>x.RecalcStyleDuration),polls:median(name,x=>x.polls),events:median(name,x=>x.events),svgInitial:median(name,x=>x.setup.svg)}));
  fs.writeFileSync('mobile-perf-results.json',JSON.stringify({browser:browser.version(),rate,measureMs,results,summary},null,2));
  console.log('SUMMARY '+JSON.stringify(summary));
 } finally {await browser.close();server.close();}
}
main().catch(e=>{console.error(e);server.close();process.exitCode=1;});
