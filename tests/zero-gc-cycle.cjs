'use strict';
const {chromium}=require('playwright-core'),assert=require('node:assert/strict'),fs=require('node:fs'),http=require('node:http');
const mode=process.env.LEAN_BUILD||'candidate',input=process.env.LEAN_INPUT||'hits',cpu=Number(process.env.LEAN_CPU||8),song=process.env.LEAN_SONG||'Electric Signal',duration=Number(process.env.LEAN_MS||78000),file=mode==='baseline'?'bench-input/zero_fx.html':'docs/index.html';
const gcMode=process.env.GC_MODE||'off',runs=Number(process.env.GC_RUNS||2),phases=[];assert(['off','pre','prepost'].includes(gcMode));
const rawHtml=fs.readFileSync(file,'utf8'),anchor='const t=ac.currentTime+.18+4*p;';assert(rawHtml.includes(anchor));
const html=rawHtml.replace(anchor,"await globalThis.__bpGCPhase('pre');if(gen!==generation)return;"+anchor);
const server=http.createServer((req,res)=>{if(req.url!=='/'){res.writeHead(404);res.end();return}res.setHeader('Content-Type','text/html; charset=utf-8');res.end(html)});
(async()=>{await new Promise(r=>server.listen(0,'127.0.0.1',r));const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--mute-audio','--autoplay-policy=no-user-gesture-required']});try{
 const context=await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:2,isMobile:true,hasTouch:true,serviceWorkers:'block'}),page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));await page.route('**/*',r=>r.request().url().startsWith('http://127.0.0.1:')?r.continue():r.abort());const cdp=await context.newCDPSession(page);await cdp.send('Emulation.setCPUThrottlingRate',{rate:cpu});await cdp.send('Performance.enable');
 await page.exposeBinding('__bpGCPhase',async (_source,phase)=>{
  const enabled=gcMode==='prepost'||(gcMode==='pre'&&phase==='pre');
  const before=await cdp.send('Runtime.getHeapUsage'),domBefore=await cdp.send('Memory.getDOMCounters'),t=performance.now();
  if(enabled)await cdp.send('HeapProfiler.collectGarbage');
  const ms=performance.now()-t,after=await cdp.send('Runtime.getHeapUsage'),domAfter=await cdp.send('Memory.getDOMCounters');
  const row={phase,enabled,ms,before,after,domBefore,domAfter};phases.push(row);return row;
 });
 await page.goto('http://127.0.0.1:'+server.address().port+'/',{waitUntil:'domcontentloaded'});
 const nav=process.env.MENU_NAV||'direct',domOnLoad=await cdp.send('Memory.getDOMCounters');let domOnMenu=null;const stageId=await page.evaluate(({song,nav})=>{loadRecordedBacking=async st=>({buffer:ac.createBuffer(2,Math.ceil((totalBeats(st)*60/st.bpm+1)*ac.sampleRate),ac.sampleRate),source:'menu-silence'});applyLevel('hard');$('songLevel').value='hard';const i=stages.findIndex(s=>s.title===song);if(nav==='menu')showScreen('select');else{setStage(i);showScreen('play');draw()}return i},{song:song,nav});if(nav==='menu'){domOnMenu=await cdp.send('Memory.getDOMCounters');await page.locator('[data-stage="'+stageId+'"]').tap();await page.waitForFunction(i=>screen==='play'&&stage===i,stageId)}const domAfterChoice=await cdp.send('Memory.getDOMCounters');const menuCards=await page.locator('#songList [data-stage]').count();
 await page.evaluate(()=>{const originalFinish=finish;finish=function(){originalFinish();if(!run)globalThis.__bpGCPostPromise=globalThis.__bpGCPhase('post')}});
 const results=[];
 for(let attempt=1;attempt<=runs;attempt++){
 await page.evaluate(()=>{globalThis.__bpGCPostPromise=null});
 await page.locator(attempt===1?'#pad':'#retry').tap();await page.waitForFunction(()=>run&&audioAt(performance.now())>run.start+.05,{},{timeout:20000});
 const heapBefore=await cdp.send('Runtime.getHeapUsage'),domBefore=await cdp.send('Memory.getDOMCounters');const result=await page.evaluate(async ({duration,input})=>{const r=run,start=performance.now(),audioStart=audioAt(start),end=start+duration,gaps=new Float64Array(Math.ceil(duration/4)+32),long=[];let count=0,last=0,probe=0,running=true,events=0,maxDelivery=0;
  // No wrappers on frame, scroll, mark, hit, or HUD; no periodic event-loop probe.
  const tick=()=>{if(!running||run!==r)return;const t=performance.now();if(last){const gap=t-last;gaps[count++]=gap;if(gap>25)long.push({gap,at:t-start})}last=t;probe=requestAnimationFrame(tick)};probe=requestAnimationFrame(tick);
  const due=input==='hits'?r.targets.map(n=>start+(r.start+n.timeBeat*r.p+r.offset+correction('touch')/1000-audioStart)*1000).filter(t=>t>=start+30&&t<=end-100):[];
  const timers=due.map(t=>setTimeout(()=>{if(run===r){events++;maxDelivery=Math.max(maxDelivery,performance.now()-t);hit('touch',t)}},Math.max(0,t-performance.now())));
  await new Promise(r=>setTimeout(r,Math.max(0,end-performance.now())));running=false;cancelAnimationFrame(probe);for(const t of timers)clearTimeout(t);
  return {count,over25:long.length,max:Math.max(...gaps.subarray(0,count)),long,events,expected:due.length,done:r.done,targets:r.targets.length,points:r.points,extra:r.extra,completed:run!==r,maxDelivery};
 },{duration,input});assert.deepEqual(errors,[]);assert(result.count>1000);assert(result.completed);assert.equal(result.events,result.expected);assert.equal(result.points,result.events*1000);assert.equal(result.extra,0);assert.equal(result.done,result.targets);
 const heapAfter=await cdp.send('Runtime.getHeapUsage'),domAfter=await cdp.send('Memory.getDOMCounters');await page.waitForFunction(()=>globalThis.__bpGCPostPromise!==null);await page.evaluate(()=>globalThis.__bpGCPostPromise);
 const out={attempt,gcMode,nav,domOnLoad,domOnMenu,domAfterChoice,menuCards,mode,input,cpu,song,duration,heapBefore,heapAfter,domBefore,domAfter,...result,phases:phases.slice(-2)};
 assert.equal(out.phases[0].phase,'pre');assert.equal(out.phases[1].phase,'post');
 results.push(out);console.log('GC_PAIR '+JSON.stringify(out));}
 fs.writeFileSync('gc-'+mode+'-'+gcMode+'.json',JSON.stringify(results,null,2));
 }finally{await browser.close();server.close()}})().catch(e=>{console.error(e);server.close();process.exitCode=1});
