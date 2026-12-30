'use strict';
self.onmessage=async ({data:{index,level}})=>{
 try{
  if(!Number.isInteger(index)||index<0||index>=100||!['auto','easy','normal','hard','default'].includes(level))throw Error('Invalid chart request');
  const r=await fetch('./charts/shard-'+Math.floor(index/10)+'.json',{cache:'force-cache'});
  if(!r.ok)throw Error('Chart download failed: '+r.status);
  const row=(await r.json())[index%10],bars=level==='default'?row.bars:row.levels?.[level]||row.levels?.auto||row.bars;
  if(!Array.isArray(bars)||!bars.length)throw Error('Invalid chart');
  self.postMessage({title:row.title,bpm:row.bpm,bars});
 }catch(e){self.postMessage({error:String(e.message||e)})}
};
