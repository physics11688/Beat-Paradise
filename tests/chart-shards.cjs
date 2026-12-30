'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const read=p=>fs.readFileSync(path.join(__dirname,'..',p),'utf8'),html=read('docs/index.html'),baseline=read('bench-input/zero_fx.html');
const authored=JSON.parse(baseline.match(/^const stages=(.*);$/m)[1]),metadata=JSON.parse(html.match(/^const stages=(.*);$/m)[1]);
const files=Array.from({length:10},(_,n)=>JSON.parse(read('docs/charts/shard-'+n+'.json')));
assert.equal(metadata.length,authored.length);assert.equal(authored.length,100);
const expected=(i,l)=>l==='default'?authored[i].bars:authored[i].levels[l];
const same=(a,b)=>assert.equal(JSON.stringify(a),JSON.stringify(b));
(async()=>{
 let row;const self={postMessage:r=>{row=r}},fetch=async url=>{const n=Number(url.match(/shard-(\d+)\.json$/)[1]);return {ok:true,json:async()=>files[n]}};
 vm.runInNewContext(read('docs/chart-worker.js'),{self,fetch});
 let verified=0;for(let i=0;i<authored.length;i++){
  const {bars,levels,...meta}=authored[i];same(metadata[i],meta);const f=files[Math.floor(i/10)][i%10];same(f,{title:meta.title,bpm:meta.bpm,bars,levels});
  for(const level of ['default','auto','easy','normal','hard']){row=null;await self.onmessage({data:{index:i,level}});assert(!row.error);same(row.bars,expected(i,level));verified++}
 }
 await self.onmessage({data:{index:-1,level:'hard'}});assert(row.error);
 const instances=[];class Worker{constructor(){instances.push(this);this.ended=false}postMessage(msg){this.msg=msg}terminate(){this.ended=true}}
 const ctx=vm.createContext({Worker,console,setTimeout,clearTimeout,$:()=>({textContent:''}),assert});
 const code=html.slice(html.indexOf('const stages='),html.indexOf('let stage=',html.indexOf('const stages=')));
 vm.runInContext(code+'\nlet stage=0;',ctx);const run=s=>vm.runInContext(s,ctx);
 const a=run('ensureStageChart(0)');assert.equal(instances.length,1);assert.equal(run('ensureStageChart(0)'),a);
 run('stage=1');const b=run('ensureStageChart(1)');assert(instances[0].ended);assert.equal(await a,null);
 instances[0].onmessage({data:{title:authored[0].title,bpm:authored[0].bpm,bars:expected(0,'auto')}});assert.equal(run('activeChartStage'),-1);
 const cur=instances[1];cur.onmessage({data:{title:authored[1].title,bpm:authored[1].bpm,bars:expected(1,'auto')}});same(await b,expected(1,'auto'));assert(cur.ended);
 assert.equal(run('activeChartStage'),1);assert.equal(run('stages.filter(s=>Array.isArray(s.bars)).length'),1);
 same(await run('ensureStageChart(1)'),expected(1,'auto'));assert.equal(instances.length,2);
 run("requestedLevel='hard'");const c=run('ensureStageChart(1)');assert.equal(run('stages[1].bars'),null);instances[2].onmessage({data:{title:authored[1].title,bpm:authored[1].bpm,bars:expected(1,'hard')}});same(await c,expected(1,'hard'));assert(instances[2].ended);
 run('clearLoadedChart()');assert.equal(run('stages.filter(s=>Array.isArray(s.bars)).length'),0);
 run('stage=2');const d=run('ensureStageChart(2)');instances[3].onmessage({data:{title:'wrong',bpm:authored[2].bpm,bars:expected(2,'hard')}});assert.equal(await d,null);assert(instances[3].ended);
 console.log('SHARDS '+JSON.stringify({songs:authored.length,verified,shards:files.length,terminated:instances.every(w=>w.ended),appBytes:Buffer.byteLength(html),baselineBytes:Buffer.byteLength(baseline)}));
})().catch(e=>{console.error(e);process.exitCode=1});
