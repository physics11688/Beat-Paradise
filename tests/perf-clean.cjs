'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const vm = require('node:vm');

// A diagnostic changes one path in the served HTML, never production code.
const cases=['album'];
const original = fs.readFileSync('docs/index.html', 'utf8').replaceAll('\r\n','\n');
function replaceOnce(html, from, to) {
  assert.equal(html.split(from).length, 2, 'Expected exactly one match: ' + from);
  return html.replace(from, to);
}
function fixture(name){
  let html=original;
  const variant=process.env.PHASE;let chartSource;
  if(variant==='worker'||variant==='pack'){
    const a=html.indexOf('const stages=')+13,b=html.indexOf('];',a)+1;
    chartSource=html.slice(a,b);const raw=JSON.parse(chartSource);
    const packed=raw.map(({bars,levels,...meta})=>({...meta,chartText:JSON.stringify(levels)}));
    assert(raw.every((st,i)=>JSON.stringify(st.levels)===packed[i].chartText));
    const decl='window.bpCatalog'+';let activeLevel="auto";for(const st of stages){Object.defineProperty(st,"bars",{get(){if(!this.levels){this.levels=JSON.parse(this.chartText);delete this.chartText}return this.levels[activeLevel]||this.levels.auto}})}';
    html=html.slice(0,a)+decl+html.slice(b);
    html=replaceOnce(html,'function applyLevel(l){for(const s of stages)if(s.levels)s.bars=s.levels[l]||s.levels.auto}', 'function applyLevel(l){activeLevel=l;for(const s of stages)if(!Object.getOwnPropertyDescriptor(s,"bars")?.get&&s.levels)s.bars=s.levels[l]||s.levels.auto}');
  }
  if(variant==='quiet'){
    html=replaceOnce(html,"run.lastDance=stamp;document.querySelectorAll('.dancer').forEach","run.lastDance=stamp;(run.dancers??=document.querySelectorAll('.dancer')).forEach");
    html=replaceOnce(html,'const status=b<0?', 'const barKey=b<0?-Math.max(1,Math.min(4,Math.ceil(-b))):barAt(stages[stage],b);if(run.cachedBar!==barKey){run.cachedBar=barKey;const status=b<0?');
    html=replaceOnce(html,"$('status').textContent=status}if(b<0)", "$('status').textContent=status}}if(b<0)");
    html=replaceOnce(html,'function pollPads(){let pads;', "window.addEventListener('gamepadconnected',()=>{clearTimeout(padLoop);pollPads(true)});function pollPads(force=false){if(!force&&run&&!padStates.size&&!learning){padLoop=setTimeout(pollPads,250);return}let pads;");
  }
  html=replaceOnce(html,'g.first=first;g.last=last;', 'const began=performance.now();g.first=first;g.last=last;');
  html=replaceOnce(html,'live.set(j,{node,keys});\n }','live.set(j,{node,keys});\n }\n'+" const stats=window.barStats??={max:0,total:bars.length,changes:0,end:0};\n stats.max=Math.max(stats.max,live.size);stats.changes++;stats.end=Math.max(stats.end,last+1);"+'; (window.swaps??=[]).push([began,performance.now()]);');
  html=replaceOnce(html,'if(!g||!g.head||!g.err)return;',"if(!g||!g.head||!g.err){if(run&&Math.abs(n.timeBeat-scoreViewBeat)<1)window.unpainted=(window.unpainted||0)+1;return}");
  if(chartSource){
    const loader=function(){
 const variant=window.loadMode;
 const pack=function(data){
  const songs=JSON.parse(data);
  for(const st of songs){
    const levels=st.levels;
    for(const arr of Object.values(levels)){
      if(arr.length!==st.bars.length)throw Error('bar count');
      for(let i=0;i<arr.length;i++){
        const beats=bar=>bar.reduce((a,n)=>a+n[0],0);
        if(Math.abs(beats(arr[i])-beats(st.bars[i]))>.00001)throw Error('meter '+st.title);
      }
    }
    st.chartText=JSON.stringify(levels);delete st.levels;delete st.bars;
  }
  return songs;
 };
 const script=document.getElementById('gameSource');
 function boot(songs){window.bpCatalog=songs;const node=document.createElement('script');node.textContent=script.textContent;script.remove();document.body.appendChild(node);window.readyAt=performance.now()}
 const src=document.getElementById('chartSource'),data=src.textContent;src.remove();
 if(variant==='pack'){boot(pack(data));return}
 const url=URL.createObjectURL(new Blob(['const pack='+pack.toString()+';onmessage=e=>postMessage(pack(e.data))'],{type:'text/javascript'}));
 const w=new Worker(url);
 w.onmessage=e=>{URL.revokeObjectURL(url);w.terminate();boot(e.data)};
 w.onerror=e=>{window.loadFailure=e.message};
 w.postMessage(data);
};
    html=html.replace('<script>',()=>'<script type="text/plain" id="gameSource">').replace('</body>',()=>'<script type="application/json" id="chartSource">'+chartSource+'</script><script>window.loadMode="'+variant+'";('+loader.toString()+')()</script></body>');
  }
  return html;
}
if (process.argv.includes('--validate')) {
  for (const name of cases) {
    const html = fixture(name);
    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    assert.equal(scripts.length, 1);
    new vm.Script(scripts[0][1]);
    console.log(name + ' OK');
  }
  // Check the fixed-cursor invariant on every shipped chart and width.
  // Extract only the existing chart declarations and pure score geometry.
  const start = original.indexOf('const stages=');
  const end = original.indexOf('];',start)+2;
  const from = original.indexOf('function swingRatio(');
  const to = original.indexOf('// A score token',from);
  assert(start>=0 && end>start && from>end && to>from);
  const check = new Function(original.slice(start,end)+'\n'+original.slice(from,to)+`
    let charts=0, samples=0, maxError=0, maxMotionError=0;
    for(const st of stages)for(const bars of Object.values({original:st.bars,...st.levels})){
      const song={...st,bars}, map=scoreSpacing(song);
      charts++;
      for(const bar of map.bars)for(let k=0;k<bar.times.length;k++)
        if(bar.times[k]!==bar.positions[k])throw Error('Nonlinear score map');
      for(const width of [220,320,390,768,1100]){
        const l=scoreViewportLayout(width,song), total=totalBeats(song), x0=l.anchor-scoreX(0,l.w)*l.glyphScale, x1=l.anchor-scoreX(total,l.w)*l.glyphScale;
        for(let b=0;b<=total;b+=1/16){
          const x=scoreX(b,l.w)*l.glyphScale,y=scoreNotationX(b,l.w,map)*l.glyphScale;
          if(!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(l.anchor))throw Error('Invalid score geometry');
          maxError=Math.max(maxError,Math.abs(y-x));
          maxMotionError=Math.max(maxMotionError,Math.abs(l.anchor-x-(x0+(x1-x0)*b/total))); samples++;
        }
      }
    }
    return {songs:stages.length,charts,samples,maxError,maxMotionError};
  `)();
  assert(check.maxError<1e-8 && check.maxMotionError<1e-8);
  console.log('CURSOR '+JSON.stringify(check));
  process.exit(0);
}

const {chromium} = require('playwright-core');
const name = 'album',phase=process.env.PHASE||'first';
const input = 'hits';
const cpu = Number(process.env.PERF_CPU || 1);
const index=Number(process.env.TRACK);
const track=JSON.parse(fs.readFileSync('docs/audio/manifest.json','utf8')).tracks[index];
const song=track.title;
assert(/^[a-zA-Z0-9_-]+\.mp3$/.test(track.file));
const delay=Number(process.env.DELAY||0);
const trial = index+1;
const realAudio=true;
assert(cases.includes(name));
assert(['none', 'hits'].includes(input));
const html = fixture(name);
const server = http.createServer((req, res) => {
  if (req.url === '/') {
    res.setHeader('Content-Type', 'text/html; charset=utf-8');
    res.end(html); return;
  }
  const files=['manifest.json','sync.mp3',track.file];
  const file=files.find(f=>req.url==='/audio/'+f);
  if(realAudio&&file){
    res.setHeader('Content-Type',file.endsWith('.json')?'application/json':'audio/mpeg');
    res.end(fs.readFileSync('docs/audio/'+file)); return;
  }
  res.writeHead(404); res.end();
});

async function main() {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN || undefined, headless: true, ignoreDefaultArgs:['--mute-audio'],
    args: ['--no-sandbox','--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required']
  });
  try {
    const context = await browser.newContext({
      viewport: {width:390,height:844}, deviceScaleFactor:2, isMobile:true, hasTouch:true, serviceWorkers:'block'
    });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    await page.route('**/*', r => r.request().url().startsWith('http://127.0.0.1:') ? r.continue() : r.abort());
    const cdp = await context.newCDPSession(page);
    await cdp.send('Emulation.setCPUThrottlingRate', {rate:cpu});
    await cdp.send('Performance.enable');
    await page.goto('http://127.0.0.1:' + server.address().port + '/', {waitUntil:'domcontentloaded'});
    if(phase==='worker'||phase==='pack')await page.waitForFunction(()=>window.readyAt||window.loadFailure,null,{timeout:15000});
    const readyMs=await page.evaluate(()=>performance.now());
    const stageId = await page.evaluate(({song,realAudio}) => {
      $('clickOn').checked=false;
      applyLevel('hard');
      $('songLevel').value = 'hard';
      showScreen('select');
      return stages.findIndex(s => s.title === song);
    }, {song,realAudio});
    assert(stageId >= 0);
    await page.locator('[data-stage="' + stageId + '"]').tap();
    await page.waitForFunction(i => screen === 'play' && stage === i, stageId);
    const expanded=await page.evaluate(()=>stages.filter(st=>st.levels).length);
    const tapAt=Date.now();
    await page.locator('#pad').tap();
    await page.waitForFunction(() => run && ac.state === 'running', null, {timeout:20000});

    const startupMs=Date.now()-tapAt;
    const audio = await page.evaluate(() => ({
      file:recordedCache?.file||null, decodeShift, mode:renderMode,
      contextState:ac.state, sourceDuration:musicSource?.buffer?.duration
    }));
    if(realAudio)assert(audio.file===track.file && audio.sourceDuration>0 && Number.isFinite(audio.decodeShift));
    if (process.env.PERF_SYNC === '1') {
      // Dedicated geometry/sync probe; computed style reads are never made
      // during the independent frame-gap benchmark.
      await page.waitForFunction(() => run && audioAt(performance.now()) > run.start+.15);
      const sample = () => page.evaluate(async () => {
        const rows=[];
        for(let i=0;i<24;i++){
          await new Promise(r=>requestAnimationFrame(r));
          const g=scoreGeometry,r=run,stamp=performance.now();
          const beat=Math.max(0,Math.min(totalBeats(stages[stage]),(audioAt(stamp)-r.start)/r.p));
          const expected=g.anchor-scoreX(beat,g.w)*g.glyphScale;
          const actual=new DOMMatrixReadOnly(getComputedStyle(g.strip).transform).m41;
          const phaseMs=Math.abs(actual-expected)*r.p*1000/g.beatPx;
          const cursorError=Math.abs(parseFloat(getComputedStyle(g.head).left)-g.anchor);
          rows.push({phaseMs,cursorError,width:g.width});
        }
        return rows;
      });
      const beforeResize=await sample();
      await page.setViewportSize({width:430,height:844});
      await page.waitForFunction(()=>scoreGeometry && Math.abs(scoreGeometry.width-$('score').clientWidth)<.5);
      const afterResize=await sample();
      await page.locator('#stop').tap();
      const stopped=await page.evaluate(()=>!run && !$('scoreStrip').getAnimations().some(a=>a.playState==='running'));
      const rows=[...beforeResize,...afterResize];
      const sync={name,song,realAudio,audio,maxPhaseMs:Math.max(...rows.map(r=>r.phaseMs)),maxCursorError:Math.max(...rows.map(r=>r.cursorError)),widths:[...new Set(rows.map(r=>r.width))],stopped,errors};
      console.log('SYNC '+JSON.stringify(sync));
      assert.deepEqual(errors,[]);
      assert(stopped && sync.widths.length>1);
      assert(sync.maxPhaseMs<=25,'Score position deviates from audio clock: '+sync.maxPhaseMs);
      assert(sync.maxCursorError<=.05,'Cursor geometry changed');
      return;
    }

    const heapBefore = await cdp.send('Runtime.getHeapUsage');
    const domBefore = await cdp.send('Memory.getDOMCounters');
    const metricsBefore = await cdp.send('Performance.getMetrics');

    const tracing=process.env.PERF_TRACE==='1';
    let traceDone;
    if(tracing){
      traceDone=new Promise(r=>cdp.once('Tracing.tracingComplete',r));
      await cdp.send('Tracing.start',{categories:'toplevel,devtools.timeline,disabled-by-default-devtools.timeline.frame,v8,disabled-by-default-v8.gc,blink.user_timing',options:'record-as-much-as-possible',transferMode:'ReturnAsStream'});
    }
    const result = await page.evaluate(async ({input,tracing,delay,stabilize}) => {
      const originalClock=audioAt;
      let measuring=false,used,stamp;
      audioAt=function(t){const a=originalClock(t);if(measuring){used=a;stamp=t}return a};
      const r = run, start = performance.now(), audioStart = audioAt(start);
      if(tracing)performance.mark('PERF_CLEAN_BEGIN');
      const firstBeat = start + (r.start-audioStart)*1000;
      const analyser=ac.createAnalyser();analyser.fftSize=1024;musicSource.connect(analyser);
      const wave=new Float32Array(1024),peaks=[];
      const lastBeat = firstBeat + totalBeats(stages[stage])*r.p*1000;
      const probes=[.12,.45,.8].map(f=>setTimeout(()=>{
        analyser.getFloatTimeDomainData(wave);let peak=0;
        for(let i=0;i<wave.length;i++)peak=Math.max(peak,Math.abs(wave[i]));
        peaks.push(+peak.toFixed(5));
      },firstBeat-start+f*(lastBeat-firstBeat)));
      const offset0=audioStart-start/1000;
      const early=ac.getOutputTimestamp();
      const target = r.targets.map(n=>r.start+n.timeBeat*r.p+r.offset+correction('touch')/1000);
      const timing=[];
      let late=offset0;
      const due = input === 'hits' ? r.targets.map(n =>
        start + (r.start+n.timeBeat*r.p+r.offset+correction('touch')/1000-audioStart)*1000
      ) : [];
      if (firstBeat <= start || due.some(t => t < start+30)) throw Error('Probe did not start in count-in');
      const samples = new Float64Array(Math.ceil((lastBeat-start+5000)/4));
      const timestamps = new Float64Array(samples.length);
      let count=0, last=0, probe=0, events=0, maxDelivery=0, completed=false;
      if(input==='hits'){
        await new Promise(done=>setTimeout(done,Math.max(0,firstBeat-performance.now()-230)));
        const now=performance.now();
        late=audioAt(now)-now/1000;
        if(stabilize)for(let i=0;i<due.length;i++)due[i]=(target[i]-late)*1000;
      }
      const timers = due.map((t,i) => setTimeout(() => {
        if (run === r) {
          events++;
          maxDelivery = Math.max(maxDelivery, performance.now()-t);
          const arrival=performance.now();measuring=true;
          hit('touch',t);measuring=false;
          timing.push([arrival-t,stamp-t,1000*(used-target[i]),1000*(used-stamp/1000-offset0),1000*(used-stamp/1000-late)]);
        }
      }, Math.max(0,t+delay-performance.now())));
      try {
        await new Promise((resolve,reject) => {
          const watchdog = setTimeout(() => reject(Error('Song did not finish')), lastBeat-start+10000);
          const tick = () => {
            if (run !== r) { completed=true; clearTimeout(watchdog); resolve(); return; }
            const t = performance.now();
            if (last) {
              if (count >= samples.length) { clearTimeout(watchdog); reject(Error('Probe overflow')); return; }
              samples[count] = t-last;
              timestamps[count++] = t;
            }
            last=t;
            probe=requestAnimationFrame(tick);
          };
          probe=requestAnimationFrame(tick);
        });
      } finally {
        cancelAnimationFrame(probe);
        for (const timer of timers) clearTimeout(timer);
      }
      if(tracing)performance.mark('PERF_CLEAN_END');
      const long=[], countIn=[], active=[];
      let max=0;
      for (let i=0;i<count;i++) {
        // Use a fixed start/end estimate based on Web Audio at probe initialization.
        const gap=samples[i], t=timestamps[i];
        if (t < firstBeat) { if (gap>25) countIn.push({gap,at:t-firstBeat}); continue; }
        max=Math.max(max,gap);
        if(gap>25) long.push({gap,at:t-firstBeat});
        if(t<=lastBeat) active.push(gap);
      }
      audioAt=originalClock;
      const maxAbs=i=>Math.max(0,...timing.map(a=>Math.abs(a[i])));
      const off=i=>timing.filter(a=>Math.abs(a[i])>10).length;
      const clock={initial:early.performanceTime,change:(late-offset0)*1000,sub:maxAbs(1),err:maxAbs(2),off:off(2),earlyOff:off(3),lateOff:off(4),lateMax:maxAbs(4),miss:r.targets.filter(n=>n.state===2).length,wrong:r.targets.filter(n=>n.state===1&&Math.abs(n.error)>10).length,disagree:r.targets.filter((n,i)=>n.state===1&&Math.abs(n.error-timing[i]?.[2])>.01).length};
      const intervals=a=>(a||[]).filter(x=>x[1]>firstBeat).map(([t,u])=>[t-firstBeat,u-t]);
      const swaps=intervals(window.swaps),preps=intervals(window.preps);
      const during=long.filter(g=>g.at<=lastBeat-firstBeat);
      return {inSong:during.length,maxInSong:active.reduce((a,b)=>Math.max(a,b),0),over50:during.filter(g=>g.gap>=50).length,swaps,preps,bars:window.barStats,unpainted:window.unpainted||0,clock,timing,peaks,count,over25:long.length,max,long,countInOver25:countIn.length,countIn,
        activeFrames:active.length,events,expected:due.length,done:r.done,targets:r.targets.length,
        points:r.points,extra:r.extra,completed,maxDelivery,probeLeadMs:firstBeat-start,songMs:lastBeat-firstBeat};
    }, {input,tracing,delay,stabilize:name==='stable'});
    let traceSummary=null;
    if(tracing){
      await cdp.send('Tracing.end');
      const completion=await traceDone;
      assert(completion.stream);
      const chunks=[];
      for(;;){
        const r=await cdp.send('IO.read',{handle:completion.stream,size:1048576});
        chunks.push(r.base64Encoded?Buffer.from(r.data,'base64'):Buffer.from(r.data));
        if(r.eof)break;
      }
      await cdp.send('IO.close',{handle:completion.stream});
      const raw=JSON.parse(Buffer.concat(chunks).toString('utf8')).traceEvents;
      const begin=raw.find(e=>e.name==='PERF_CLEAN_BEGIN'),end=raw.find(e=>e.name==='PERF_CLEAN_END');
      assert(begin&&end,'Trace markers missing');
      const complete=[], stacks=new Map();
      for(const e of raw){
        if(e.ph==='X'&&Number.isFinite(e.dur)){complete.push(e);continue}
        const key=e.pid+':'+e.tid;
        if(e.ph==='B'){if(!stacks.has(key))stacks.set(key,[]);stacks.get(key).push(e)}
        if(e.ph==='E'){const b=stacks.get(key)?.pop();if(b)complete.push({...b,ph:'X',dur:Math.max(0,e.ts-b.ts)})}
      }
      const main=complete.filter(e=>e.pid===begin.pid&&e.tid===begin.tid&&e.dur>=500&&e.ts<end.ts&&e.ts+e.dur>begin.ts);
      const categories=/(?:GC|FireAnimationFrame|FunctionCall|UpdateLayoutTree|Layout|PrePaint|Paint|Raster|Composite|Commit|RunTask)/;
      const specific=main.filter(e=>categories.test(e.name));
      const details=[];const gapDetails=result.long.map(g=>{
        const to=begin.ts+(g.at+result.probeLeadMs)*1000,from=to-g.gap*1000;
        const overlap=e=>Math.max(0,Math.min(to,e.ts+e.dur)-Math.max(from,e.ts))/1000;
        if(g.gap>=50){
          const active=main.filter(e=>overlap(e)>0);
          const sum=re=>{let stop=from,total=0;for(const e of active.filter(e=>re.test(e.name)).sort((a,b)=>a.ts-b.ts)){const end=Math.min(to,e.ts+e.dur);total+=Math.max(0,end-Math.max(stop,e.ts));stop=Math.max(stop,end)}return +(total/1000).toFixed(1)};
          details.push([+g.gap.toFixed(1),sum(/GC/),sum(/^Paint$/),sum(/Layout|PrePaint/),sum(/FireAnimationFrame|TimerFire|EventDispatch/),sum(/RunTask/),Math.round(g.at)]);
        }
        return {gap:g.gap,at:g.at,events:specific.filter(e=>overlap(e)>=1).map(e=>({name:e.name,ms:e.dur/1000,overlap:overlap(e)})).sort((a,b)=>b.overlap-a.overlap).slice(0,8)};
      });
      const summary={};
      for(const g of gapDetails)for(const n of new Set(g.events.map(e=>e.name)))summary[n]=(summary[n]||0)+1;
      const gc=main.filter(e=>/^(MajorGC|MinorGC|V8\.GCIncrementalMarkingStart)$/.test(e.name));
      const starts=gc.filter(e=>e.name==='V8.GCIncrementalMarkingStart');
      const first=begin.ts+result.probeLeadMs*1000;
      const durations=starts.map(e=>[+((e.ts-first)/1000).toFixed(1),+(e.dur/1000).toFixed(2)]);
      traceSummary={durations,details,maxGC:Math.max(0,...gc.map(e=>e.dur/1000)),gcOver40:gc.filter(e=>e.dur>=40000).length,dataLoss:completion.dataLossOccurred||false,events:raw.length,mainEvents:main.length,gaps:result.long.length,unattributed:gapDetails.filter(g=>g.events.length===0).length,overlapCount:summary,worst:gapDetails.sort((a,b)=>b.gap-a.gap).slice(0,10)};
      console.log('TRACE '+JSON.stringify(traceSummary));
    }
    const metricsAfter = await cdp.send('Performance.getMetrics');
    const before = Object.fromEntries(metricsBefore.metrics.map(m => [m.name,m.value]));
    const after = Object.fromEntries(metricsAfter.metrics.map(m => [m.name,m.value]));
    const metrics = Object.fromEntries(['TaskDuration','ScriptDuration','LayoutDuration','LayoutCount','RecalcStyleDuration','RecalcStyleCount'].map(k => [k,after[k]-before[k]]));
    const heapAfter = await cdp.send('Runtime.getHeapUsage');
    const domAfter = await cdp.send('Memory.getDOMCounters');
    const costs=a=>+Math.max(0,...a.map(x=>x[1])).toFixed(2);
    const hits=a=>result.long.filter(g=>g.gap>=50&&a.some(([t,d])=>t<g.at&&t+d>g.at-g.gap)).length;
    console.log('SUMMARY '+JSON.stringify({readyMs,expanded,phase,version:browser.version(),dropTimes:result.long.filter(g=>g.at<=result.songMs).map(g=>[Math.round(g.at),+g.gap.toFixed(2)]),stageId,targets:result.targets,done:result.done,completed:result.completed,errors:errors.length,during:result.inSong,maxInSong:+result.maxInSong.toFixed(2),over50:result.over50,frames:result.activeFrames,songMs:result.songMs,startupMs,starts:traceSummary?.durations,jsHeap:heapBefore.usedSize,backing:heapBefore.backingStorageSize,swapMax:costs(result.swaps),prepMax:costs(result.preps),swapLong:hits(result.swaps),prepLong:hits(result.preps),prepCount:result.preps.length,bars:result.bars,unpainted:result.unpainted,clock:result.clock,details:traceSummary?.details,name,input,song,trial,file:audio.file,peaks:result.peaks,gaps:result.over25,worst:+result.max.toFixed(1),long:result.long.filter(g=>g.gap>=50).length,over100:result.long.filter(g=>g.gap>=100).length,extra:result.extra,points:result.points,events:result.events,delivery:+result.maxDelivery.toFixed(1),nodes:domBefore.nodes,task:+metrics.TaskDuration.toFixed(2),gc:traceSummary?.maxGC,gc40:traceSummary?.gcOver40,loss:traceSummary?.dataLoss}));
    const out = {name,delay,input,cpu,song,trial,realAudio,audio,tracing,traceSummary,browser:browser.version(),metrics,heapBefore,heapAfter,domBefore,domAfter,errors,...result};
    fs.writeFileSync('perf-'+phase+'-'+name+'-'+trial+'.json',JSON.stringify(out,null,2));
    console.log('PERF '+JSON.stringify(out));
    assert.deepEqual(errors, []);
    assert(result.peaks.length===3 && Math.max(...result.peaks)>0.001);
    {assert(result.bars.end===result.bars.total&&result.bars.max<result.bars.total);assert.equal(result.unpainted,0)}
    assert(result.count > 1000 && result.completed);
    assert.equal(result.events, result.expected);
    assert.equal(result.expected, input === 'hits' ? result.targets : 0);
    if(delay && name==='control'){assert(result.extra>0);return}
    assert.equal(result.points, result.events*1000);
    assert.equal(result.extra,0);
    assert.equal(result.done,result.targets);
    const restored=await page.evaluate(i=>{
      showScreen('select');
      const button=document.querySelector('[data-stage="'+i+'"]');
      if(!button || button.disabled)return false;
      button.click();
      return screen==='play' && stage===i && !!scoreGeometry?.strip?.isConnected;
    },stageId);
    assert(restored,'Song selection after play did not restore');
    console.log('RESTORED '+name);
  } finally {
    await browser.close();
  }
}
main().catch(e => {console.error(e);process.exitCode=1;}).finally(() => server.close());
