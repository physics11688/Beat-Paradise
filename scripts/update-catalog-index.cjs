'use strict';
const fs=require('node:fs');
const path=require('node:path');
function catalogSignature(s){let h=2166136261,k=0x9e3779b9;for(let i=0;i<s.length;i++){const c=s.charCodeAt(i);h=Math.imul(h^c,16777619);k=Math.imul(k+c,2246822519)}return [s.length,h>>>0,k>>>0]}
function indexCatalogSource(source) {
 const space=(i)=>{while(i<source.length&&/\s/.test(source[i]))i++;return i};
 function endOf(i){i=space(i);const c=source[i];if(c==='"'){for(let j=i+1;j<source.length;j++){if(source[j]==='\\')j++;else if(source[j]==='"')return j+1}throw Error('Unclosed string')}if(c==='['||c==='{'){let depth=1;for(let j=i+1;j<source.length;j++){const x=source[j];if(x==='"'){j=endOf(j)-1;continue}if(x==='['||x==='{')depth++;else if(x===']'||x==='}')if(--depth===0)return j+1}throw Error('Unclosed container')}let j=i;while(j<source.length&&!/[\s,\]}]/.test(source[j]))j++;if(j===i)throw Error('Bad value');return j}
 function fields(start){const out=[];let i=space(start+1);if(source[start]!=='{')throw Error('Expected object');while(source[i]!=='}'){const e=endOf(i),k=JSON.parse(source.slice(i,e));i=space(e);if(source[i++]!==':')throw Error('Expected colon');i=space(i);const end=endOf(i);out.push([k,i,end]);i=space(end);if(source[i]===',')i=space(i+1);else if(source[i]!=='}')throw Error('Expected object end')}return out}
 const rows=[],prefix='const stages=',start=source.indexOf(prefix)+prefix.length;if(source[start]!=='[')throw Error('Missing catalog');
 let i=space(start+1);while(source[i]!==']'){const end=endOf(i),meta={},raw={};for(const [k,a,b] of fields(i)){if(k==='bars')raw.default=[a,b];else if(k==='levels'){for(const [level,x,y] of fields(a))raw[level]=[x,y]}else meta[k]=JSON.parse(source.slice(a,b))}if(!raw.default)throw Error('Missing bars');rows.push([meta,raw]);i=space(end);if(source[i]===',')i=space(i+1);else if(source[i]!==']')throw Error('Expected array end')}
 return {signature:catalogSignature(source),rows}
}
const file=process.argv.slice(2).find(a=>!a.startsWith('--'))||path.join(__dirname,'../docs/index.html');
let html=fs.readFileSync(file,'utf8');const p=html.indexOf('function authoredCatalog(){'),q=html.indexOf('\nconst packedCharts',p);if(p<0||q<p)throw Error('Missing authoredCatalog');const src=new Function(html.slice(p,q)+'\nreturn authoredCatalog.toString()')();const index=indexCatalogSource(src),row='const PACKED_CATALOG_INDEX='+JSON.stringify(index)+';';const re=/^const PACKED_CATALOG_INDEX=.*;$/m;if(!re.test(html))throw Error('Missing generated index marker');const updated=html.replace(re,()=>row);if(process.argv.includes('--check')){if(updated!==html)throw Error('Stale catalog index');console.log('PASS: generated catalog index is current')}else{fs.writeFileSync(file,updated);console.log('Indexed '+index.rows.length+' songs')}
