'use strict';
// Fixed versions; never edits main or fetches accompaniment audio.
// Usage: node tests/mobile-perf-browser.cjs
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const configs = process.env.BENCH_CONFIG==='both'?['zero_fx','compact']:process.env.BENCH_CONFIG==='baseline'?['zero_fx']:['compact'];
const dir = path.resolve('bench-input');
const measureMs = Number(process.env.BENCH_MS || 18000);
const benchSong=process.env.BENCH_SONG||'Electric Signal';
const trials = Number(process.env.BENCH_TRIALS || 3);
const rate = Number(process.env.BENCH_CPU || 4);
const q = (a, n) => { if (!a.length) return null; const sorted = a.slice().sort((x,y)=>x-y); return sorted[Math.max(0,Math.ceil(sorted.length*n)-1)]; };
const round = n => Number.isFinite(n) ? Math.round(n*100)/100 : null;
const summarize = a => ({ count:a.length, p50:round(q(a,.50)), p95:round(q(a,.95)), p99:round(q(a,.99)), max:round(q(a,1)), sum:round(a.reduce((x,y)=>x+y,0)) });
const server = http.createServer((req,res)=>{
  const m = /^\/(zero_fx|compact)\/index\.html$/.exec(req.url);
  if (!m) {res.writeHead(404);res.end();return;}
  res.writeHead(200, {'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'});
  res.end(fs.readFileSync(path.join(dir,m[1]+'.html')));
});
const metricMap = r => Object.fromEntries(r.metrics.map(x=>[x.name,x.value]));
async function auditCompact(browser,port){
 const context=await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:2,isMobile:true,hasTouch:true,serviceWorkers:'block'});
 const values=[];try{
  for(const name of ['zero_fx','compact']){
   const page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(String(e)));await page.route('**/*',r=>r.request().url().startsWith('http://127.0.0.1:')?r.continue():r.abort());
   await page.goto('http://127.0.0.1:'+port+'/'+name+'/index.html',{waitUntil:'domcontentloaded'});
   const v=await page.evaluate(async()=>{
    if(typeof makeComboChime!=='undefined'){
      const rate=48000,offset=960;for(const base of [72,76,79]){const sample=await makeComboChime(rate,base),ref=new OfflineAudioContext(1,sample.length+offset,rate);[0,4,7,12].forEach((d,i)=>synthTone(ref,ref.destination,()=>{},.02+i*.055,base+d,.07,i===3?.3:.12,'triangle'));const expected=(await ref.startRendering()).getChannelData(0),actual=sample.getChannelData(0);let e=0,p=0;for(let i=0;i<actual.length;i++){const x=expected[i+offset];e+=(x-actual[i])**2;p+=x*x}if(Math.sqrt(e/p)>.002)throw Error('combo waveform mismatch: '+Math.sqrt(e/p));}
    }
    applyLevel('hard');setStage(stages.findIndex(s=>s.title==='Electric Signal'));showScreen('play');draw();
    const padVisual=$('padPressedVisual');if(padVisual){const pad=$('pad');document.body.classList.add('playing');setPadMode('tap');const before=getComputedStyle(padVisual).opacity;pad.classList.add('strike');const after=getComputedStyle(padVisual).opacity,rect=pad.getBoundingClientRect(),overlay=padVisual.getBoundingClientRect();if(before!=='0'||after!=='1'||Math.abs(rect.width-overlay.width)>.1||Math.abs(rect.height-overlay.height)>.1)throw Error('pad layer visual mismatch');pad.classList.remove('strike');document.body.classList.remove('playing');setPadMode('ready');}
    if(typeof packedCharts!=='undefined'){const count=stages.filter(st=>packedCharts.get(st)?.cache).length;if(count!==1)throw Error('expected exactly one materialized chart, got '+count);if(JSON.stringify(stages[stage].bars)!==JSON.stringify(stages[stage].levels.hard))throw Error('lazy chart mismatch');console.log('Materialized charts: '+count)}
    return [0,3.75,8.25,15.5,32.25,63.75,96.5,127.5,158.5].map(beat=>{
     scoreViewBeat=beat;positionScore();const rect=$('score').getBoundingClientRect(),staff=($('scoreFixedStaff')||$('scoreStaff')).querySelector('path').getBoundingClientRect();
     const notes=[...scoreMarks].map(([beat,m])=>{const rr=m.head.getBoundingClientRect();return {beat,x:rr.x-rect.x,y:rr.y-rect.y,w:rr.width,h:rr.height}}).filter(n=>n.x+n.w/2>=1&&n.x+n.w/2<=rect.width-1).sort((a,b)=>a.beat-b.beat);
     return {notes,staffY:staff.y-rect.y,head:scoreGeometry.headX,window:scoreGeometry.mounted.size,span:scoreGeometry.pool.span};
    })
   });
   values.push(v);assert.equal(errors.length,0,errors.join('; '));await page.locator('#score').screenshot({path:'score-'+name+'.png'});await page.close();
  }
  let max=0,count=0;for(let i=0;i<values[0].length;i++){const a=values[0][i],b=values[1][i];assert.equal(a.notes.length,b.notes.length);assert(Math.abs(a.staffY-b.staffY)<.05);assert.equal(a.head,b.head);for(let j=0;j<a.notes.length;j++){assert.equal(a.notes[j].beat,b.notes[j].beat);for(const k of ['x','y','w','h'])max=Math.max(max,Math.abs(a.notes[j][k]-b.notes[j][k]));count++}}
  assert(max<.05);console.log('VISUAL '+JSON.stringify({visibleNotesCompared:count,maxCssPixelDiff:max,windows:values.map(v=>v.map(x=>x.window)),span:values.map(v=>v[0].span)}));
 }finally{await context.close()}
}
async function main() {
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const browser = await chromium.launch({executablePath:process.env.CHROME_BIN || undefined, headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--mute-audio','--autoplay-policy=no-user-gesture-required']});
 console.log('Browser:',browser.version(),'CPU throttle:',rate,'duration:',measureMs,'repeats:',trials);
 const results=[];
 try {
  await auditCompact(browser,server.address().port);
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
     const setup=await page.evaluate(title=>{
      // Silent, predecoded two-channel accompaniment; otherwise run the real app.
      loadRecordedBacking=async st=>({buffer:ac.createBuffer(2,Math.ceil((totalBeats(st)*60/st.bpm+1)*ac.sampleRate),ac.sampleRate),source:'benchmark-silence'});
      applyLevel('hard');
      const idx=stages.findIndex(s=>s.title===title);
      if(idx<0)throw Error('benchmark chart missing');
      const m=window.__bench={on:false,frame:[],gap:[],scroll:[],hit:[],arrival:[],probe:[],mount:[],draw:[],last:0,lastHit:0,lastMount:0,longGaps:[],hudLag:[],visualLag:[],markPending:new WeakMap(),newSources:0,polls:0,events:0};
      const origDraw=draw;draw=function(...a){const t=performance.now(),out=origDraw(...a);m.draw.push(performance.now()-t);return out;};
      setStage(idx);showScreen('play');draw();
      const origFrame=frame;frame=function(){if(!m.on)return origFrame();const t=performance.now(),out=origFrame();m.frame.push(performance.now()-t);return out;};
      const origScroll=scrollScore;scrollScore=function(...a){if(!m.on)return origScroll(...a);const t=performance.now(),first=scoreGeometry?.first,last=scoreGeometry?.last,out=origScroll(...a),dt=performance.now()-t;m.scroll.push(dt);if(first!==scoreGeometry?.first||last!==scoreGeometry?.last){m.mount.push(dt);m.lastMount=performance.now();}return out;};
      const origHit=hit;hit=function(...a){if(!m.on)return origHit(...a);const t=performance.now(),before=visualQueue.length,out=origHit(...a);if(visualQueue.length>before){const n=visualQueue.at(-1)?.n;if(n)m.markPending.set(n,t)}m.hit.push(performance.now()-t);m.lastHit=performance.now();return out;};
      const origMark=mark;mark=function(n,...a){if(m.on&&m.markPending.has(n)){m.visualLag.push(performance.now()-m.markPending.get(n));m.markPending.delete(n)}return origMark(n,...a)};
      const origPoll=pollPads;pollPads=function(){if(m.on)m.polls++;return origPoll();};
      const origUpdate=update;update=function(){if(m.on&&run&&Number.isFinite(run.hudDirtySince))m.hudLag.push(performance.now()-run.hudDirtySince);return origUpdate();};
      return {title:stages[idx].title,bpm:stages[idx].bpm,bars:stages[idx].bars.length,targets:notesFor(stages[idx]).length,svg:document.getElementById('scoreStrip').querySelectorAll('*').length,draws:m.draw.slice(),latencyPriority:typeof latencyPriority==='undefined'?null:latencyPriority};
     },benchSong);
     await page.locator('#pad').tap();
     await page.waitForFunction(()=>!!run&&!!ac,{},{timeout:20000});
     await page.waitForFunction(()=>run&&audioAt(performance.now())>=run.start+.05,{},{timeout:20000});
     if(name==='compact')assert(await page.evaluate(()=>comboChimeBuffers?.byBase.size===3),'missing pre-rendered chimes');
     const preparation=await page.evaluate(()=>{const create=ac.createBufferSource.bind(ac),m=window.__bench;ac.createBufferSource=()=>{if(m.on)m.newSources++;return create()};const p=typeof transientAudioPool==='undefined'?null:transientAudioPool;return {reserved:p?Object.values(p).reduce((n,x)=>n+x.nodes.length,0):0}});
     const before=metricMap(await cdp.send('Performance.getMetrics'));
     const domBefore=await cdp.send('Memory.getDOMCounters');
     const data=await page.evaluate(async ms=>{
      const m=window.__bench,r=run,start=performance.now(),audioStart=audioAt(start),end=start+ms;
      const due=r.targets.map(n=>start+(r.start+n.timeBeat*r.p+r.offset+correction('touch')/1000-audioStart)*1000).filter(t=>t>=start+30&&t<=end-100);
      m.measureStart=start;m.on=true;
      // Independent display-refresh observer. Not the game's intentionally sparse JS frame().
      // Preallocate to avoid allocating per sample; use callback-arrival time as in the former gate.
      const gaps=new Float64Array(Math.ceil(ms/4)+32);let count=0,last=0,probeRaf=0;
      const probe=()=>{if(!m.on||run!==r)return;const now=performance.now();if(last){const gap=now-last;if(count<gaps.length)gaps[count++]=gap;if(gap>25)m.longGaps.push({gap,at:now-start,priorFrame:m.frame.at(-1),hitAge:m.lastHit?now-m.lastHit:null,mountAge:m.lastMount?now-m.lastMount:null})}last=now;probeRaf=requestAnimationFrame(probe)};
      probeRaf=requestAnimationFrame(probe);
      // Schedule at identical chart timings. Use intended event timestamp so delivery
      // slippage is measured separately from the game's correction/math.
      const tasks=due.map(t=>setTimeout(()=>{if(run!==r)return;m.events++;m.arrival.push(Math.max(0,performance.now()-t));hit('touch',t)},Math.max(0,t-performance.now())));
      await new Promise(resolve=>setTimeout(resolve,Math.max(0,end-performance.now())));
      m.on=false;cancelAnimationFrame(probeRaf);m.gap=Array.from(gaps.subarray(0,count));for(const timer of tasks)clearTimeout(timer);
      return {completed:run!==r,tiled:!!scoreGeometry.tiled,tileCount:scoreGeometry.tileCount||0,marks:scoreMarks.size,frame:m.frame,gap:m.gap,longGaps:m.longGaps,scroll:m.scroll,hit:m.hit,arrival:m.arrival,hudLag:m.hudLag,visualLag:m.visualLag,probe:m.probe,mount:m.mount,draw:m.draw,pool:{entries:scoreGeometry.pool.entries.size??scoreGeometry.pool.entries.length,peak:scoreGeometry.pool.peakEntries??scoreGeometry.pool.entries.length,idle:scoreGeometry.pool.idle??0,fallback:scoreGeometry.pool.fallback??0,builds:scoreGeometry.pool.builds??scoreGeometry.pool.entries.length},polls:m.polls,newSources:m.newSources,events:m.events,expected:due.length,elapsed:performance.now()-start,done:r.done,points:r.points,extra:r.extra,svg:document.getElementById('scoreStrip').querySelectorAll('*').length};
     },measureMs);
     const after=metricMap(await cdp.send('Performance.getMetrics'));
     const domAfter=await cdp.send('Memory.getDOMCounters');
     assert.equal(errors.length,0,name+': '+errors.join('; '));
     assert(data.gap.length>100,'insufficient frames: '+name);
     assert.equal(data.events,data.expected,'missing simulated inputs: '+name);assert.equal(data.points,data.events*1000,'score mismatch: '+name);assert.equal(data.extra,0);assert(data.visualLag.length>=data.events-1,'missing visual mark delivery');assert.equal(data.polls,0,'disconnected gamepad should not poll during play');if(name==='compact'){assert(preparation.reserved>0,'missing audio reservation');assert.equal(data.newSources,0,'unexpected buffer-source creation during normal chart playback')}assert.equal(data.completed,true,'full song did not complete: '+name);
     const elapsed=data.elapsed, over25=data.gap.filter(x=>x>25).length;
     const result={name,attempt:attempt+1,setup,completed:data.completed,tiled:data.tiled,tileCount:data.tileCount,marks:data.marks,elapsed:round(elapsed),frame:summarize(data.frame),gap:summarize(data.gap),scroll:summarize(data.scroll),hit:summarize(data.hit),delivery:summarize(data.arrival),hudLag:summarize(data.hudLag),visualLag:summarize(data.visualLag),probe:summarize(data.probe),mount:summarize(data.mount),draw:summarize(data.draw),pool:data.pool,domBefore,domAfter,over25,longGaps:data.longGaps.slice(0,25),over25PerSecond:round(over25*1000/elapsed),over50:data.gap.filter(x=>x>50).length,polls:data.polls,newSources:data.newSources,reserved:preparation.reserved,expected:data.expected,events:data.events,done:data.done,points:data.points,extra:data.extra,svgEnd:data.svg};
     result.heapBefore=before.JSHeapUsedSize;result.heapAfter=after.JSHeapUsedSize;for (const k of ['TaskDuration','ScriptDuration','LayoutDuration','RecalcStyleDuration','LayoutCount','RecalcStyleCount'])result[k]=round((after[k]-before[k])*(k.endsWith('Duration')?1000:1));
     results.push(result);console.log('TRIAL '+JSON.stringify(result));
    }finally{await context.close()}
   }
  }
  const median=(name,f)=>{const a=results.filter(x=>x.name===name).map(f).filter(Number.isFinite).sort((x,y)=>x-y);return a.length?round((a[Math.floor((a.length-1)/2)]+a[Math.ceil((a.length-1)/2)])/2):null};
  const summary=configs.map(name=>({name,runs:results.filter(x=>x.name===name).length,zeroRuns:results.filter(x=>x.name===name&&x.over25===0).length,totalOver25:results.filter(x=>x.name===name).reduce((a,x)=>a+x.over25,0),over25:median(name,x=>x.over25),over25PerSecond:median(name,x=>x.over25PerSecond),over50:median(name,x=>x.over50),frameP95:median(name,x=>x.frame.p95),gapP95:median(name,x=>x.gap.p95),gapP99:median(name,x=>x.gap.p99),scrollP95:median(name,x=>x.scroll.p95),hitP95:median(name,x=>x.hit.p95),deliveryP95:median(name,x=>x.delivery.p95),probeP95:median(name,x=>x.probe.p95),probeP99:median(name,x=>x.probe.p99),mountMax:median(name,x=>x.mount.max),scrollMax:median(name,x=>x.scroll.max),drawMax:median(name,x=>x.draw.max),initialDrawMs:median(name,x=>x.setup.draws.reduce((a,b)=>a+b,0)),domNodes:median(name,x=>x.domAfter.nodes),poolPeak:median(name,x=>x.pool.peak),poolEnd:median(name,x=>x.pool.entries),idleBuilds:median(name,x=>x.pool.idle),fallbackBuilds:median(name,x=>x.pool.fallback),taskMs:median(name,x=>x.TaskDuration),layoutMs:median(name,x=>x.LayoutDuration),styleMs:median(name,x=>x.RecalcStyleDuration),polls:median(name,x=>x.polls),events:median(name,x=>x.events),svgInitial:median(name,x=>x.setup.svg)}));
  fs.writeFileSync('mobile-perf-results.json',JSON.stringify({browser:browser.version(),rate,measureMs,results,summary},null,2));
  console.log('SUMMARY '+JSON.stringify(summary));
  const failures=results.filter(r=>r.name==='compact'&&r.over25!==0);if(failures.length)throw Error('ZERO FRAME GAP GATE FAILED: '+failures.map(r=>r.setup.title+': '+r.over25+' gaps >25 ms').join('; '));console.log(configs.includes('compact')?'ZERO FRAME GAP GATE PASS':'BASELINE MEASUREMENT ONLY');
 } finally {await browser.close();server.close();}
}
main().catch(e=>{console.error(e);server.close();process.exitCode=1;});
