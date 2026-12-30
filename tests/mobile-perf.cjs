// Run: node tests/mobile-perf.cjs (no dependencies; geometry and state, not browser/device timings).
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'../docs/index.html'),'utf8');
const script=html.slice(html.lastIndexOf('<script>')+8,html.lastIndexOf('</script>'));
new vm.Script(script);
const block=(a,b)=>{const x=script.indexOf(a),y=script.indexOf(b,x+1);assert(x>=0&&y>x,a);return script.slice(x,y)};
class Node {
 constructor(){this.style={};this.attrs={};this.children=[];this.isConnected=true;this.dataset={};this.checked=true}
 setAttribute(k,v){this.attrs[k]=String(v)}
 append(...nodes){for(const n of nodes)this.insertBefore(n,null)}
 insertBefore(n,next){if(n.parent){const old=n.parent.children.indexOf(n);if(old>=0)n.parent.children.splice(old,1)}n.parent=this;const i=next?this.children.indexOf(next):this.children.length;assert(i>=0);this.children.splice(i,0,n)}
 remove(){const i=this.parent.children.indexOf(this);assert(i>=0);this.parent.children.splice(i,1);this.parent=null}
 set innerHTML(s){this._html=s;this.marks=[...s.matchAll(/data-beat="([^"]+)"/g)].map(m=>{const n=new Node();n.dataset.beat=m[1];n.head=new Node();n.err=new Node();n.querySelector=sel=>sel==='.head'?n.head:n.err;return n})}
 get innerHTML(){return this._html||''}
 querySelectorAll(){return this.marks||[]}
}
const el=new Map(),$=id=>{if(!el.has(id))el.set(id,new Node());return el.get(id)};
const score=$('score');Object.defineProperty(score,'innerHTML',{set(s){this._html=s;for(const id of ['scoreStrip','playhead','scoreStaff','scoreContent','scoreBarLines','scoreNotes'])el.set(id,new Node())},get(){return this._html}});
let createdNodes=0;const listeners={},window={innerWidth:360,addEventListener:(name,cb)=>listeners[name]=cb},document={hidden:false,createElementNS:()=>{createdNodes++;return new Node()},addEventListener:(name,cb)=>listeners[name]=cb};
let timers=new Map(),timerId=0;const navigator={getGamepads:()=>ctx.devices};const events=[];
const fakeSetTimeout=(f,delay)=>{let id=++timerId;timers.set(id,{f,delay});return id},fakeClearTimeout=id=>timers.delete(id);
const ctx=vm.createContext({assert,console,$,window,document,nodeCount:()=>createdNodes,navigator,setTimeout:fakeSetTimeout,clearTimeout:fakeClearTimeout,devices:[],events,reducedFx:{matches:true},safeGet:()=>null,safeSet:()=>{},hit:(...a)=>events.push(a),validTime:t=>t});
vm.runInContext(block('const stages=','let stage=')+'\nlet stage=0,run=null,cal=null,starting=false,latencyPriority=false;\n'+block('function swingRatio','function refreshScoreGeometry')+'\n'+block('function mark(n,','function hitRing(')+'\n'+block('function collectMisses','let playFrameUI=')+'\n'+block('let padLatency=','function padPollDelay')+block('function padPollDelay','function suspendPadPoll')+block('function suspendPadPoll',"window.addEventListener('pageshow'")+ "window.addEventListener('pageshow',()=>{padSuspended=false;padStates.clear();wakePadPoll()});",ctx);
const run=code=>vm.runInContext(code,ctx);
const geometry=run(`(()=>{
 const widths=[320,360,430,768,1440],levels=['auto','easy','normal','hard'];let checked=0,peakBars=0,peakRatio=0,phoneOld=0,phoneNew=0,phoneTotal=0;
 for(stage=0;stage<stages.length;stage++)for(const level of levels){
  const st=stages[stage];st.bars=st.levels[level];run=null;
  for(const width of widths){
   $('score').clientWidth=width;draw();const g=scoreGeometry,beats=totalBeats(st),before=nodeCount();
   // All beats in both directions; forward and backward sweeps exercise hysteresis and remounting.
   const positions=[];for(let b=0;b<=beats;b+=1)positions.push(b);positions.push(beats);for(let b=beats;b>=0;b-=4)positions.push(b);
   let max=0;
   for(const b of positions){
    scoreViewBeat=b;positionScore();
    const range=scoreVisibleRange(b,g),left=scoreX(b,g.w)-g.anchor/g.glyphScale,right=left+width/g.glyphScale;
    assert(g.first<=range.first&&g.last>=range.last,'visible bar absent: '+stage+' '+level+' '+width+' '+b);
    assert(g.tileStart<=Math.max(0,left)+1e-7,'left crop');assert(g.tileEnd>=Math.min(g.total,right)-1e-7,'right crop');
    assert.equal(g.mounted.size,g.last-g.first+1);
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
 return {charts:stages.length*levels.length,widths,positions:checked,peakBars,peakRatio,phoneOld,phoneNew,phoneTotal};
})()`);
console.log('Geometry:',geometry);
const tiledGeometry=run(`(()=>{
 const widths=[320,360,430,768,1440],levels=['auto','easy','normal','hard'];let layouts=0,tiled=0,fallback=0,positions=0,maxTiles=0,marks=0;
 for(stage=0;stage<stages.length;stage++)for(const level of levels){
  const st=stages[stage];st.bars=st.levels[level];run=null;
  for(const width of widths){
   $('score').clientWidth=width;draw(false,true);const g=scoreGeometry;layouts++;
   if(!g.tiled){fallback++;continue}
   tiled++;maxTiles=Math.max(maxTiles,g.tileCount);
   const plan=scoreTilePlan(st,g,g.total,g.pool,1);
   assert.equal(plan.length,g.tileCount);assert.equal(plan[0].x,0);assert.equal(plan.at(-1).end,g.total);
   for(let i=0;i<plan.length;i++){const p=plan[i];assert(p.last>=p.first&&p.end>p.x);if(i){assert.equal(p.first,plan[i-1].last+1);assert.equal(p.x,plan[i-1].end)}}
   assert.equal(g.mounted.size,st.bars.length);assert.equal(g.lines.size,st.bars.length+1);
   assert.equal(scoreMarks.size,notesFor(st).length);marks+=scoreMarks.size;
   const before=nodeCount(),beats=totalBeats(st);
   for(const b of [0,.5,beats*.2,beats*.5,beats*.9,beats,beats*.7,0]){
    scoreViewBeat=b;positionScore();const range=scoreVisibleRange(b,g);
    assert(g.first<=range.first&&g.last>=range.last);assert.equal(g.tileStart,0);assert.equal(g.tileEnd,g.total);
    assert.equal(g.mounted.size,st.bars.length);assert.equal(nodeCount(),before,'tile allocated during scroll');
    const tx=Number(g.strip.style.transform.match(/translate3d\\(([-.\\d]+)px/)[1]);
    assert(Math.abs(tx+scoreX(b,g.w)*g.glyphScale-g.anchor)<1e-7,'tile world position mismatch');
    assert(Math.abs(g.headX-(g.anchor+(scoreNotationX(b,g.w,g.map)-scoreX(b,g.w))*g.glyphScale))<=0.000501);
    positions++;
   }
   const first=notesFor(st)[0];if(first){first.state=1;first.error=8;mark(first,false);assert.equal(scoreMarks.get(first.beat).err.textContent,'◎');scoreViewBeat=beats;positionScore();assert.equal(scoreMarks.get(first.beat).err.textContent,'◎');scoreViewBeat=0;positionScore();assert.equal(scoreMarks.get(first.beat).err.textContent,'◎')}
   assert.equal(scoreTilePlan(st,g,g.total,g.pool,100),null,'high DPR memory limit');
  }
 }
 return {layouts,tiled,fallback,positions,maxTiles,marks};
})()`);
console.log('Tiled geometry:',tiledGeometry);
assert(tiledGeometry.tiled>0);

run(`stage=0;$('score').clientWidth=360;run=null;draw();const prepared=scoreGeometry.pool,countBeforeRun=nodeCount();run={targets:notesFor(stages[stage])};draw();assert.equal(scoreGeometry.pool,prepared,'preview pool must be reused on start');assert.equal(nodeCount(),countBeforeRun);
const first=run.targets[0];first.state=1;first.error=8;mark(first,false);assert.equal(scoreMarks.get(first.beat).err.textContent,'◎');
scoreViewBeat=totalBeats(stages[stage]);positionScore();assert(!scoreMarks.has(first.beat));
scoreViewBeat=0;positionScore();assert.equal(scoreMarks.get(first.beat).err.textContent,'◎');
first.state=2;draw(true);assert.equal(scoreMarks.get(first.beat).err.textContent,'×');
$('score').clientWidth=430;draw(true);assert.equal(scoreMarks.get(first.beat).err.textContent,'×');
run=null;draw();assert.notEqual(scoreGeometry.pool,prepared);assert.equal(scoreMarks.get(first.beat).err.textContent,undefined);
run={demo:false,start:10,p:.5,offset:.02,maxCorrection:.04,window:.07,combo:5,done:1,missIndex:0,targets:[{timeBeat:0,state:1},{timeBeat:1,state:0},{timeBeat:2,state:0}]};
assert.equal(collectMisses(10.6),null);assert.equal(run.missIndex,1);assert.equal(collectMisses(10.8).length,1);assert.equal(run.targets[1].state,2);assert.equal(run.combo,0);assert.equal(run.done,2);assert.equal(collectMisses(10.8),null);run.demo=true;assert.equal(collectMisses(12),null);assert.equal(run.targets[2].state,0);run=null;`);
const delay=()=>{assert.equal(timers.size,1);return [...timers.values()][0].delay};
const tick=()=>{assert.equal(timers.size,1);const [id,{f}]=[...timers.entries()][0];timers.delete(id);f()};
run('wakePadPoll()');assert.equal(delay(),0);tick();assert.equal(delay(),250);
run('run={demo:false};wakePadPoll()');tick();assert.equal(delay(),100);
const pad={index:0,id:'USB',timestamp:123,buttons:[{pressed:false,value:0},{pressed:false,value:0}]};ctx.devices=[pad];listeners.gamepadconnected();tick();assert.equal(delay(),4);assert.equal(events.length,0);
pad.buttons[0].pressed=true;pad.buttons[1].value=.7;tick();assert.equal(events.length,1);tick();assert.equal(events.length,1);
pad.buttons[0].pressed=false;pad.buttons[1].value=0;tick();pad.buttons[0].pressed=true;tick();assert.equal(events.length,2);
run('run=null');tick();assert.equal(delay(),16);$('padLearn').onclick();tick();assert.equal(delay(),4);
pad.buttons[0].pressed=false;tick();pad.buttons[1].value=.7;tick();assert.equal(run('padBinding.button'),1);assert.equal(delay(),16);
run('run={demo:false}');pad.buttons[1].value=0;tick();pad.buttons[0].pressed=true;tick();assert.equal(events.length,2);
pad.buttons[1].value=.7;tick();assert.equal(events.length,3);
document.hidden=true;listeners.visibilitychange();assert.equal(timers.size,0);document.hidden=false;listeners.visibilitychange();tick();assert.equal(events.length,3);assert.equal(delay(),4);
ctx.devices=[];listeners.gamepaddisconnected({gamepad:pad});tick();assert.equal(delay(),100);listeners.pagehide();assert.equal(timers.size,0);listeners.pageshow();tick();assert.equal(delay(),100);
console.log('PASS: score position, window, marks, miss cutoff, pad polling, binding, visibility.');
