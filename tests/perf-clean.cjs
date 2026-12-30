'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const vm = require('node:vm');

// A diagnostic changes one path in the served HTML, never production code.
const cases = ['miss','bar','idle','play','reuse','combo','ripple','control', 'head-transform', 'head-fixed', 'score-motion', 'scene-off', 'score-off', 'marks-off', 'hud-off'];
const original = fs.readFileSync('docs/index.html', 'utf8');
function replaceOnce(html, from, to) {
  assert.equal(html.split(from).length, 2, 'Expected exactly one match: ' + from);
  return html.replace(from, to);
}
function fixture(name) {
  let html = original;
  if(['miss','idle'].includes(name)){
    html=replaceOnce(html,'font-size="10" text-anchor="middle"></text></g>', 'font-size="14" font-weight="700" fill="#c44262" visibility="hidden" text-anchor="middle">×</text></g>');
    html=replaceOnce(html,"const e=g.err;e.setAttribute('fill',color);","const e=g.err;e.setAttribute('visibility','visible');if(n.state===2)return;e.setAttribute('fill',color);");
  }
  if(['bar','idle','play'].includes(name)){
    html=replaceOnce(html,'<progress id="progress" value="0" max="1"></progress>', '<div id="progress" role="progressbar" aria-label="演奏の進捗" aria-valuenow="0" style="background:#ddd;border-radius:5px;overflow:hidden"><div style="background:var(--pink);height:100%;transform-origin:left;transform:scaleX(0);will-change:transform"></div></div>');
    html=replaceOnce(html,'function frame(){', "function setProgress(x){const p=$('progress');p.firstElementChild.style.transform='scaleX('+x+')';const pct=String(Math.round(100*x));if(p.getAttribute('aria-valuenow')!==pct)p.setAttribute('aria-valuenow',pct)}function frame(){");
    html=html.replaceAll("$('progress').value=0;",'setProgress(0);');
    html=replaceOnce(html,"$('progress').value=Math.min(1,b/totalBeats(stages[stage]))","setProgress(Math.min(1,b/totalBeats(stages[stage])))");
  }
  if(name==='play')name='ripple';
  if(['bar','idle','miss'].includes(name))name='control';
  if(name==='combo'||name==='reuse'){
    // Don't build hidden scores or discard a pristine SVG at count-in.
    html=replaceOnce(html,"$('progress').value=0;draw()}","$('progress').value=0;if(screen==='play')draw()}");
    html=replaceOnce(html,"scoreGeometry={...layout,strip:", "scoreGeometry={...layout,song:st,dirty:false,strip:");
    html=replaceOnce(html,"function mark(n){if(!n.state)return;","function mark(n){if(!n.state)return;if(scoreGeometry)scoreGeometry.dirty=true;");
    html=replaceOnce(html,"draw();frame()}catch","if(scoreGeometry?.song!==stages[stage]||scoreGeometry.dirty||!scoreGeometry.strip.isConnected||Math.abs(scoreGeometry.width-$('score').clientWidth)>.5)draw();else scrollScore(0,true);frame()}catch");
    name=name==='combo'?'score-motion':'control';
  }
  if(name==='ripple'){
    html=replaceOnce(html,'ring.getAnimations().forEach(a=>a.cancel());ring.animate(', 'ring._bpAnim?.cancel();ring._bpAnim=ring.animate(');
    name='control';
  }
  if (name === 'head-transform') {
    html = replaceOnce(html, '#score #playhead{position:absolute;', '#score #playhead{position:absolute;left:0;will-change:transform;');
    html = replaceOnce(html, 'if(head.style.left!==left)head.style.left=left;', "scoreGeometry.headX=left;const transform='translate3d('+left+',0,0)';if(head.style.transform!==transform)head.style.transform=transform;");
    html = replaceOnce(html, 'r.style.left=head.style.left;', "r.style.left=scoreGeometry?.headX||'0px';");
  } else if (name === 'head-fixed') {
    // The current notation map has positions[k] === times[k], so the
    // playhead is stationary. Place it only when the geometry is rebuilt.
    html = replaceOnce(html, "scoreGeometry={...layout,strip:$('scoreStrip'),head:$('playhead')};indexScoreMarks();", "scoreGeometry={...layout,strip:$('scoreStrip'),head:$('playhead')};scoreGeometry.head.style.left=layout.anchor+'px';indexScoreMarks();");
    html = replaceOnce(html, 'const {strip,head,anchor,glyphScale,w,map}=scoreGeometry;', 'const {strip,head,anchor,glyphScale,w}=scoreGeometry;');
    html = replaceOnce(html, "const left=(anchor+(scoreNotationX(b,w,map)*glyphScale-x))+'px',hidden=", 'const hidden=');
    html = replaceOnce(html, 'if(head.style.left!==left)head.style.left=left;', '');
  } else if (name === 'score-motion') {
    // Replace many JS transform writes with one linear composited animation.
    // Audio remains authoritative, and a seek corrects any drift over 8ms.
    html = replaceOnce(html, "function draw(preserve=false){const oldBeat", "function draw(preserve=false){if(scoreGeometry?.motion)scoreGeometry.motion.cancel();const oldBeat");
    html = replaceOnce(html, "strip.style.transform='translate3d('+(anchor-x)+'px,0,0)';", `
      const g=scoreGeometry,total=totalBeats(stages[stage]),elapsed=b*(run?.p||0)*1000;
      if(run&&scoreViewVisible&&b>0&&b<total){
        if(!g.motion){
          g.motion=strip.animate([
            {transform:'translate3d('+(anchor-scoreX(0,w)*glyphScale)+'px,0,0)'},
            {transform:'translate3d('+(anchor-scoreX(total,w)*glyphScale)+'px,0,0)'}
          ],{duration:total*run.p*1000,easing:'linear',fill:'both'});
          g.motion.currentTime=elapsed;
        }else if(Math.abs(g.motion.currentTime-elapsed)>8)g.motion.currentTime=elapsed;
      }else{
        if(g.motion){g.motion.cancel();g.motion=null}
        strip.style.transform='translate3d('+(anchor-x)+'px,0,0)';
      }`);
    html = replaceOnce(html, "run=null;$('pad').classList.remove('strike');", "run=null;if(scoreGeometry?.motion)positionScore();$('pad').classList.remove('strike');");
  } else if (name === 'scene-off') {
    const start = html.indexOf('const bounce=b>=0?');
    const end = html.indexOf('if(performance.now()-lastFlash>400)', start);
    assert(start > html.indexOf('function frame()') && end > start);
    html = html.slice(0, start) + html.slice(end);
  } else if (name === 'score-off') {
    html = replaceOnce(html, 'scrollScore(Math.max(0,b),b<totalBeats(stages[stage]));', '');
  } else if (name === 'marks-off') {
    // Disable judgment ink only, retaining scroll, scores, and effects.
    html = replaceOnce(html,'function mark(n){if(!n.state)return;', 'function mark(n){return;if(!n.state)return;');
  } else if (name === 'hud-off') {
    // Isolate the HUD/feedback update; all score/mark/scoring logic remains.
    html = replaceOnce(html,'function flash(text,good){','function flash(text,good){return;');
    html = replaceOnce(html,'function perfectFeedback(){','function perfectFeedback(){return;');
    html = replaceOnce(html,'function update(){if(!run)return;','function update(){return;if(!run)return;');
  } else assert.equal(name, 'control');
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
const name = process.env.PERF_CASE || 'control';
const input = process.env.PERF_INPUT || 'none';
const cpu = Number(process.env.PERF_CPU || 8);
const song = process.env.PERF_SONG || 'Electric Signal';
const trial = Number(process.env.PERF_TRIAL || 1);
const realAudio = process.env.PERF_REAL_AUDIO === '1';
assert(cases.includes(name));
assert(['none', 'hits'].includes(input));
const html = fixture(name);
const server = http.createServer((req, res) => {
  if (req.url === '/') {
    res.setHeader('Content-Type', 'text/html; charset=utf-8');
    res.end(html); return;
  }
  const files=['manifest.json','sync.mp3','ai-ace-electric-signal-s1e40.mp3','ai-ace-turbo-quest-s1e32.mp3'];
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
    executablePath: process.env.CHROME_BIN || undefined, headless: true,
    args: ['--no-sandbox','--disable-dev-shm-usage','--mute-audio','--autoplay-policy=no-user-gesture-required']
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
    const stageId = await page.evaluate(({song,realAudio}) => {
      // Same silent, duration-matched audio buffer in every arm. No network/decode variance.
      if(!realAudio)loadRecordedBacking = async st => ({
        buffer:ac.createBuffer(2, Math.ceil((totalBeats(st)*60/st.bpm+1)*ac.sampleRate), ac.sampleRate),
        source:'perf-silence'
      });
      applyLevel('hard');
      $('songLevel').value = 'hard';
      showScreen('select');
      return stages.findIndex(s => s.title === song);
    }, {song,realAudio});
    assert(stageId >= 0);
    await page.locator('[data-stage="' + stageId + '"]').tap();
    await page.waitForFunction(i => screen === 'play' && stage === i, stageId);
    await page.locator('#pad').tap();
    await page.waitForFunction(() => run && ac.state === 'running', null, {timeout:20000});

    const audio = await page.evaluate(() => ({
      file:recordedCache?.file||null, decodeShift, mode:renderMode,
      contextState:ac.state, sourceDuration:musicSource?.buffer?.duration
    }));
    if(realAudio)assert(audio.file && audio.sourceDuration>0 && Number.isFinite(audio.decodeShift));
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
    const result = await page.evaluate(async ({input,tracing}) => {
      const r = run, start = performance.now(), audioStart = audioAt(start);
      if(tracing)performance.mark('PERF_CLEAN_BEGIN');
      const firstBeat = start + (r.start-audioStart)*1000;
      const lastBeat = firstBeat + totalBeats(stages[stage])*r.p*1000;
      const due = input === 'hits' ? r.targets.map(n =>
        start + (r.start+n.timeBeat*r.p+r.offset+correction('touch')/1000-audioStart)*1000
      ) : [];
      if (firstBeat <= start || due.some(t => t < start+30)) throw Error('Probe did not start in count-in');
      const samples = new Float64Array(Math.ceil((lastBeat-start+5000)/4));
      const timestamps = new Float64Array(samples.length);
      let count=0, last=0, probe=0, events=0, maxDelivery=0, completed=false;
      const timers = due.map(t => setTimeout(() => {
        if (run === r) {
          events++;
          maxDelivery = Math.max(maxDelivery, performance.now()-t);
          hit('touch',t);
        }
      }, Math.max(0,t-performance.now())));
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
      return {count,over25:long.length,max,long,countInOver25:countIn.length,countIn,
        activeFrames:active.length,events,expected:due.length,done:r.done,targets:r.targets.length,
        points:r.points,extra:r.extra,completed,maxDelivery,probeLeadMs:firstBeat-start,songMs:lastBeat-firstBeat};
    }, {input,tracing});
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
      const gapDetails=result.long.map(g=>{
        const to=begin.ts+(g.at+result.probeLeadMs)*1000,from=to-g.gap*1000;
        const overlap=e=>Math.max(0,Math.min(to,e.ts+e.dur)-Math.max(from,e.ts))/1000;
        return {gap:g.gap,at:g.at,events:specific.filter(e=>overlap(e)>=1).map(e=>({name:e.name,ms:e.dur/1000,overlap:overlap(e)})).sort((a,b)=>b.overlap-a.overlap).slice(0,8)};
      });
      const summary={};
      for(const g of gapDetails)for(const n of new Set(g.events.map(e=>e.name)))summary[n]=(summary[n]||0)+1;
      traceSummary={dataLoss:completion.dataLossOccurred||false,events:raw.length,mainEvents:main.length,gaps:result.long.length,unattributed:gapDetails.filter(g=>g.events.length===0).length,overlapCount:summary,worst:gapDetails.sort((a,b)=>b.gap-a.gap).slice(0,10)};
      console.log('TRACE '+JSON.stringify(traceSummary));
    }
    const metricsAfter = await cdp.send('Performance.getMetrics');
    const before = Object.fromEntries(metricsBefore.metrics.map(m => [m.name,m.value]));
    const after = Object.fromEntries(metricsAfter.metrics.map(m => [m.name,m.value]));
    const metrics = Object.fromEntries(['TaskDuration','ScriptDuration','LayoutDuration','LayoutCount','RecalcStyleDuration','RecalcStyleCount'].map(k => [k,after[k]-before[k]]));
    const heapAfter = await cdp.send('Runtime.getHeapUsage');
    const domAfter = await cdp.send('Memory.getDOMCounters');
    const out = {name,input,cpu,song,trial,realAudio,audio,tracing,traceSummary,browser:browser.version(),metrics,heapBefore,heapAfter,domBefore,domAfter,errors,...result};
    fs.writeFileSync('perf-'+name+'-'+trial+'.json',JSON.stringify(out,null,2));
    console.log('PERF '+JSON.stringify(out));
    assert.deepEqual(errors, []);
    assert(result.count > 1000 && result.completed);
    assert.equal(result.events, result.expected);
    assert.equal(result.expected, input === 'hits' ? result.targets : 0);
    assert.equal(result.points, result.events*1000);
    assert.equal(result.extra,0);
    assert.equal(result.done,result.targets);
  } finally {
    await browser.close();
  }
}
main().catch(e => {console.error(e);process.exitCode=1;}).finally(() => server.close());
