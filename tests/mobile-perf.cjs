// Run: node tests/mobile-perf.cjs (no dependencies; geometry and state, not browser/device timings).
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'../docs/index.html'),'utf8');
const script=html.slice(html.lastIndexOf('<script>')+8,html.lastIndexOf('</script>'));
new vm.Script(script);
const block=(a,b)=>{const x=script.indexOf(a),y=script.indexOf(b,x+1);assert(x>=0&&y>x,a);return script.slice(x,y)};
class Node {
 constructor(){this.style={};this.attrs={};this.children=[];this.isConnected=true;this.dataset={};this.checked=true;this.textContent=''}
 getAttribute(k){return this.attrs[k]??null}
 removeAttribute(k){delete this.attrs[k]}
 setAttribute(k,v){this.attrs[k]=String(v)}
 append(n){this.insertBefore(n,null)}
 insertBefore(n,next){if(n.parent){const old=n.parent.children.indexOf(n);if(old>=0)n.parent.children.splice(old,1)}n.parent=this;const i=next?this.children.indexOf(next):this.children.length;assert(i>=0);this.children.splice(i,0,n)}
 remove(){const i=this.parent.children.indexOf(this);assert(i>=0);this.parent.children.splice(i,1);this.parent=null}
 set innerHTML(s){this._html=s;const parts=s.split(/<g data-score-bar="(\d+)">/);if(parts.length>1){this.children=[];for(let i=1;i<parts.length;i+=2){const n=new Node();n.setAttribute('data-score-bar',parts[i]);n.innerHTML=parts[i+1];this.append(n)}return}this.marks=[...s.matchAll(/data-beat="([^"]+)"/g)].map(m=>{const n=new Node();n.dataset.beat=m[1];n.head=new Node();n.err=new Node();n.querySelector=sel=>sel==='.head'?n.head:n.err;return n})}
 get innerHTML(){return this._html||''}
 querySelectorAll(){return this.marks||[]}
}
const el=new Map(),$=id=>{if(!el.has(id))el.set(id,new Node());return el.get(id)};
const score=$('score');Object.defineProperty(score,'innerHTML',{set(s){this._html=s;for(const id of ['scoreStrip','playhead','scoreStaff','scoreContent','scoreBarLines','scoreNotes'])el.set(id,new Node())},get(){return this._html}});
let createdNodes=0;const listeners={},window={innerWidth:360,devicePixelRatio:2,addEventListener:(name,cb)=>listeners[name]=cb},document={hidden:false,createElementNS:()=>{createdNodes++;return new Node()},addEventListener:(name,cb)=>listeners[name]=cb};
let timers=new Map(),timerId=0;const navigator={getGamepads:()=>ctx.devices};const events=[];
const fakeSetTimeout=(f,delay)=>{let id=++timerId;timers.set(id,{f,delay});return id},fakeClearTimeout=id=>timers.delete(id);
const ctx=vm.createContext({assert,console,$,window,document,nodeCount:()=>createdNodes,navigator,setTimeout:fakeSetTimeout,clearTimeout:fakeClearTimeout,devices:[],events,reducedFx:{matches:true},safeGet:()=>null,safeSet:()=>{},hit:(...a)=>events.push(a),validTime:t=>t});
vm.runInContext(block('function authoredCatalog(){','let stage=')+'\nlet stage=0,run=null,cal=null,screen=\'home\';function requestPlayFrame(){}\n'+block('function swingRatio','function refreshScoreGeometry')+'\n'+block('function mark(n,','function hitRing(')+'\n'+block('function collectMisses','let playFrameUI=')+'\n'+block('let padLatency=','function padPollDelay')+block('function padPollDelay','function suspendPadPoll')+block('function suspendPadPoll',"window.addEventListener('pageshow'")+ "window.addEventListener('pageshow',()=>{padSuspended=false;padStates.clear();wakePadPoll()});",ctx);
const run=code=>vm.runInContext(code,ctx);
const literal=script.match(/^const stages=(.*);$/m)[1],authored=JSON.parse(literal);
assert.equal(run('stages.length'),authored.length);
for(let i=0;i<authored.length;i++){assert.deepEqual(JSON.parse(run('JSON.stringify(stages['+i+'].bars)')),authored[i].bars);for(const level of Object.keys(authored[i].levels||{}))assert.deepEqual(JSON.parse(run('JSON.stringify(stages['+i+'].levels['+JSON.stringify(level)+'])')),authored[i].levels[level]);}
run('for(const st of stages)packedCharts.get(st).cache=null');
console.log('PASS: 100 authored charts and every level exactly match lazy parser');
const inkStats=run(`(()=>{let original=0,compact=0,notes=0,bars=0;const count=s=>(s.match(/<(?:g|path|text|ellipse|rect|circle)\\b/g)||[]).length,keys=s=>[...s.matchAll(/data-beat="([^"]+)"/g)].map(m=>m[1]).join(',');for(stage=0;stage<stages.length;stage++){const st=stages[stage];for(const lev of Object.keys(st.levels)){st.bars=st.levels[lev];const layout=scoreViewportLayout(390,st);for(let i=0;i<st.bars.length;i++){const x=scoreX(layout.map.starts[i],layout.w),bar=st.bars[i],pos=layout.map.bars[i].positions,a=rhythmGlyphs(bar,x,i,layout.w,pos),b=rhythmGlyphs(bar,x,i,layout.w,pos,true);assert.equal(keys(a),keys(b));original+=count(a);compact+=count(b);notes+=(a.match(/class="head"/g)||[]).length;bars++}}}return {original,compact,notes,bars}})()`);assert(inkStats.compact<inkStats.original);console.log('COMPACT_INK '+JSON.stringify(inkStats));
const geometry=run(`(()=>{
 const widths=[320,360,430,768,1440],levels=['auto','easy','normal','hard'];let checked=0,peakBars=0,peakRatio=0,phoneOld=0,phoneNew=0,phoneTotal=0,fullLayouts=0,boundedLayouts=0;
 for(stage=0;stage<stages.length;stage++)for(const level of levels){
  const st=stages[stage];st.bars=st.levels[level];run=null;
  for(const width of widths){
   $('score').clientWidth=width;draw();const g=scoreGeometry,beats=totalBeats(st),before=nodeCount();if(g.pool.full){fullLayouts++;assert.equal(g.mounted.size,st.bars.length)}else boundedLayouts++;
   // All beats in both directions; forward and backward sweeps exercise hysteresis and remounting.
   const positions=[];for(let b=0;b<=beats;b+=1)positions.push(b);positions.push(beats);for(let b=beats;b>=0;b-=4)positions.push(b);
   let max=0;
   for(const b of positions){
    scoreViewBeat=b;positionScore();
    const range=scoreVisibleRange(b,g),left=scoreX(b,g.w)-g.anchor/g.glyphScale,right=left+width/g.glyphScale;
    assert(g.first<=range.first&&g.last>=range.last,'visible bar absent: '+stage+' '+level+' '+width+' '+b);
    assert(g.tileStart<=Math.max(0,left)+1e-7,'left crop');assert(g.tileEnd>=Math.min(g.total,right)-1e-7,'right crop');
    assert.equal(g.mounted.size,g.last-g.first+1);if(g.pool.full){assert.equal(g.tileStart,0);assert.equal(g.mounted.size,st.bars.length);assert.equal(g.windowMinBeat,-Infinity);assert.equal(g.windowMaxBeat,Infinity)}
    assert.equal(g.lines.size,g.mounted.size+1);assert.equal(nodeCount(),before,'DOM allocation during scroll');assert.equal(g.content.attrs.transform,'translate('+(-g.tileStart)+' 0)');assert.equal(g.pool.entries.length,st.bars.length);
    const translate=Number(g.strip.style.transform.match(/translate3d\\(([-.\\d]+)px/)[1]);
    assert(Math.abs(translate+ (scoreX(b,g.w)-g.tileStart)*g.glyphScale-g.anchor)<1e-7,'world position mismatch');
    assert(Math.abs(g.headX-(g.anchor+(scoreNotationX(b,g.w,g.map)-scoreX(b,g.w))*g.glyphScale))<=0.000501,'playhead mismatch');assert.equal(g.head.style.transform,'translate3d('+g.headX+'px,0,0)');
    for(let i=range.first;i<=range.last;i++)assert(g.mounted.has(i));
    max=Math.max(max,g.mounted.size);checked++;
   }
   // Compare a dense chart's initial DOM node budget using the exact same glyph generator.
   if(width===360){
    const all=st.bars.map((bar,i)=>swingMark(st,i,scoreX(g.map.starts[i],g.w))+meterMark(st,i,scoreX(g.map.starts[i],g.w))+rhythmGlyphs(bar,scoreX(g.map.starts[i],g.w),i,g.w,g.map.bars[i].positions));
    const nodes=s=>(s.match(/<(?:g|text|path|circle|ellipse|rect)\\b/g)||[]).length;
    const full=all.reduce((a,s)=>a+nodes(s),0)+st.bars.length+6;let limit=0;
    for(let i=0;i<all.length;i++){let n=0;for(let j=i;j<Math.min(all.length,i+max);j++)n+=nodes(all[j])+2;limit=Math.max(limit,n+6)}
    phoneOld+=full;phoneNew+=limit;phoneTotal++;peakBars=Math.max(peakBars,max);peakRatio=Math.max(peakRatio,max/st.bars.length);
   }
  }
 }
 return {charts:stages.length*levels.length,widths,positions:checked,peakBars,peakRatio,phoneOld,phoneNew,phoneTotal,fullLayouts,boundedLayouts};
})()`);
console.log('Geometry:',geometry);
run(`stage=0;$('score').clientWidth=360;run=null;draw();const prepared=scoreGeometry.pool,countBeforeRun=nodeCount();run={targets:notesFor(stages[stage])};draw();assert.equal(scoreGeometry.pool,prepared,'preview pool must be reused on start');assert.equal(nodeCount(),countBeforeRun);
const first=run.targets[0];first.state=1;first.error=8;mark(first,false);assert.equal(scoreMarks.get(first.beat).err.textContent,'◎');
scoreViewBeat=totalBeats(stages[stage]);positionScore();assert.equal(scoreMarks.has(first.beat),scoreGeometry.pool.full);
scoreViewBeat=0;positionScore();assert.equal(scoreMarks.get(first.beat).err.textContent,'◎');
first.state=2;draw(true);assert.equal(scoreMarks.get(first.beat).err.textContent,'×');
$('score').clientWidth=430;draw(true);assert.equal(scoreMarks.get(first.beat).err.textContent,'×');
const sameWidthPool=scoreGeometry.pool,sameStrip=scoreGeometry.strip;run=null;draw();assert.equal(scoreGeometry.pool,sameWidthPool);assert.equal(scoreGeometry.strip,sameStrip);assert.equal(scoreMarks.get(first.beat).err.textContent,'');
// Highly scaled display falls back to existing bounded score; DPR change invalidates pool.
window.devicePixelRatio=16;draw();assert(!scoreGeometry.pool.full);window.devicePixelRatio=2;draw();assert(scoreGeometry.pool.full);
const countBeforeRetry=nodeCount();const retryPool=scoreGeometry.pool;run={targets:notesFor(stages[stage])};draw();assert.equal(scoreGeometry.pool,retryPool);assert.equal(nodeCount(),countBeforeRetry);assert.equal(scoreMarks.get(first.beat).err.textContent,'');
run={demo:false,start:10,p:.5,offset:.02,maxCorrection:.04,window:.07,combo:5,done:1,missIndex:0,targets:[{timeBeat:0,state:1},{timeBeat:1,state:0},{timeBeat:2,state:0}]};
assert.equal(collectMisses(10.05),null);assert.equal(run.missIndex,1,'settled hits do not cause redundant future wakeups');assert.equal(collectMisses(10.6),null);assert.equal(run.missIndex,1);assert.equal(collectMisses(10.8).length,1);assert.equal(run.targets[1].state,2);assert.equal(run.combo,0);assert.equal(run.done,2);assert.equal(collectMisses(10.8),null);run.demo=true;assert.equal(collectMisses(12),null);assert.equal(run.targets[2].state,0);run=null;`);
const delay=()=>{assert.equal(timers.size,1);return [...timers.values()][0].delay};
const tick=()=>{assert.equal(timers.size,1);const [id,{f}]=[...timers.entries()][0];timers.delete(id);f()};
run('wakePadPoll()');assert.equal(delay(),0);tick();assert.equal(timers.size,0,'home must have no repeating pad timer');
listeners.gamepadconnected();tick();assert.equal(timers.size,0,'home connection event is one-shot');
run('run={demo:false};wakePadPoll()');tick();assert.equal(timers.size,0,'no pad: game uses connection events');
const pad={index:0,id:'USB',timestamp:123,buttons:[{pressed:false,value:0},{pressed:false,value:0}]};ctx.devices=[pad];listeners.gamepadconnected();tick();assert.equal(delay(),4);assert.equal(events.length,0);
pad.buttons[0].pressed=true;pad.buttons[1].value=.7;tick();assert.equal(events.length,1);tick();assert.equal(events.length,1);
pad.buttons[0].pressed=false;pad.buttons[1].value=0;tick();pad.buttons[0].pressed=true;tick();assert.equal(events.length,2);
run('run=null;screen="settings"');tick();assert.equal(delay(),16);$('padLearn').onclick();tick();assert.equal(delay(),4);
pad.buttons[0].pressed=false;tick();pad.buttons[1].value=.7;tick();assert.equal(run('padBinding.button'),1);assert.equal(delay(),16);
run('run={demo:false};screen="play"');pad.buttons[1].value=0;tick();pad.buttons[0].pressed=true;tick();assert.equal(events.length,2);
pad.buttons[1].value=.7;tick();assert.equal(events.length,3);
document.hidden=true;listeners.visibilitychange();assert.equal(timers.size,0);document.hidden=false;listeners.visibilitychange();tick();assert.equal(events.length,3);assert.equal(delay(),4);
ctx.devices=[];listeners.gamepaddisconnected({gamepad:pad});tick();assert.equal(timers.size,0);listeners.pagehide();assert.equal(timers.size,0);listeners.pageshow();tick();assert.equal(timers.size,0);
run('run=null;screen="home"');assert.equal(timers.size,0);listeners.visibilitychange();tick();assert.equal(timers.size,0);
console.log('PASS: score position, window, marks, miss cutoff, active pad polling, binding, visibility, idle zero recurring polling.');
// Exercise real lifetime functions with a mock context and scheduled Web Audio nodes.
run(`let starting=false,calBusy=false,testing=false,sources=[],suspends=0;const ac={state:'running',suspend(){suspends++;this.state='suspended';return Promise.resolve()}};`);
run(block('const activeSoundNodes','function globalAudio'));
run(`requestIdleAudio()`);assert.equal(delay(),150);
run('starting=true;cancelIdleAudio()');assert.equal(timers.size,0);
run(`starting=false;let tail={addEventListener(name,fn){assert.equal(name,'ended');this.end=fn}};add(tail);requestIdleAudio()`);assert.equal(timers.size,0);
run('tail.end()');assert.equal(delay(),150);tick();assert.equal(run('suspends'),1);
run(`ac.state='running';testing=true;requestIdleAudio()`);assert.equal(timers.size,0);
run('testing=false;audioTestStarting=true;requestIdleAudio()');assert.equal(timers.size,0);
run('audioTestStarting=false;calBusy=true;requestIdleAudio()');assert.equal(timers.size,0);
run('calBusy=false;run={demo:false};requestIdleAudio()');assert.equal(timers.size,0);
run('run=null;requestIdleAudio()');assert.equal(delay(),150);tick();assert.equal(run('suspends'),2);
console.log('PASS: idle audio suspends only after every scheduled tail ends; live run/calibration/test guards.');

// Event-driven play scheduling: use the actual functions with controlled timers.
const callbacks=new Map();let rafId=0;
ctx.requestAnimationFrame=f=>{const id=++rafId;callbacks.set(id,f);return id};
ctx.cancelAnimationFrame=id=>callbacks.delete(id);
run('let raf=0,playWakeTimer=0,latencyPriority=true,pendingVisual=null,visualQueue=[],lastFlash=0;function frame(){}');
run(block('function cancelPlayWake','function frame()'));
run(`run={demo:false,p:.5,start:10,offset:.025,maxCorrection:.04,window:.08,targets:[{timeBeat:8}],missIndex:0,lastProgress:1000};
const mockG={motion:{run},map:{starts:[0,4,8,12,16]},last:3,st:{bars:[[],[],[],[]]},width:360,anchor:110,w:60,glyphScale:1};
function testWake(b=2,stamp=1000,now=11){return playWakeDelay(run,b,stamp,now,16,mockG)};
assert(testWake()>0,'idle should sleep between deadlines');
pendingVisual=1000;assert.equal(testWake(),0,'input must wake immediately');pendingVisual=null;
run.hudDirty=true;assert.equal(testWake(),0,'HUD follow-up must wake immediately');run.hudDirty=false;
run.strikeUntil=1010;assert.equal(testWake(),0,'pad release deadline');run.strikeUntil=0;
run.targets[0].timeBeat=1.62;assert.equal(testWake(),0,'miss deadline within next frame');run.targets[0].timeBeat=8;
latencyPriority=false;assert.equal(testWake(),0,'legacy visual path stays frame driven');latencyPriority=true;
assert.equal(testWake(.1),0,'count-in transition stays frame driven');
playWakeTimer=setTimeout(()=>{},40);requestPlayFrame();assert.equal(playWakeTimer,0);assert(raf);requestPlayFrame();
`);
assert.equal(timers.size,0);assert.equal(callbacks.size,1);run('cancelPlayWake()');assert.equal(callbacks.size,0);assert.equal(run('raf'),0);
run(`let clockReads=0;function audioAt(t){clockReads++;return t/1000+10}run={targets:[{timeBeat:10,state:0}],missIndex:0,start:10,beats:30,p:.5,offset:0,maxCorrection:0,window:.09,clockStamp:NaN,clockTime:NaN};
assert.equal(frameAudioAt(run,1000),11);assert.equal(clockReads,1);
assert.equal(frameAudioAt(run,1050),11.05);assert.equal(clockReads,1);
assert.equal(frameAudioAt(run,1100),11.1);assert.equal(clockReads,2);
run.targets[0].timeBeat=2;assert.equal(frameAudioAt(run,1125),11.125);assert.equal(clockReads,3,'imminent miss must refresh actual audio clock');
run.targets[0].timeBeat=10;run.lastInputStamp=1130;assert.equal(frameAudioAt(run,1150),11.15);assert.equal(clockReads,4,'active input keeps exact clock reads');
run=null;`);
console.log('PASS: deadline-based play scheduler, input wake, HUD, miss, exact audio checks, pad release, count-in, and cancel.');

ctx.performance={now:()=>10000};run('let inputStats=[];');
run(block('const inputStatsPool','function percentile'));
run(`for(let i=0;i<600;i++)recordInputStat(i+.5,i,'keyboard');assert.equal(inputStats.length,512);assert.equal(inputStats[0].stamp,88);assert.equal(inputStats.at(-1).stamp,599);assert.equal(new Set(inputStats).size,512);assert.equal(inputStats[0].delay,.5);
inputStats.length=0;recordInputStat(4,2,'touch');assert.equal(inputStats.length,1);assert.equal(inputStats[0].source,'touch');assert.equal(inputStats[0].stamp,2);
const note={beat:1};queueJudgment('PERFECT +0ms',true,note,true,true);const firstSlot=visualQueue[0];assert.equal(firstSlot.n,note);assert(firstSlot.perfect);clearJudgments();assert.equal(firstSlot.n,null);assert.equal(visualQueue.length,0);
queueJudgment('EXTRA',false);assert.equal(visualQueue[0],firstSlot);assert.equal(firstSlot.n,null);assert.equal(firstSlot.milestone,false);assert.equal(firstSlot.perfect,false);for(let i=0;i<70;i++)queueJudgment('EXTRA',false);assert.equal(visualQueue.length,71);clearJudgments();assert.equal(visualQueue.length,0);`);
console.log('PASS: bounded reusable diagnostic objects, correct ring ordering, reusable judgment slots, overflow and clearing.');
