'use strict';
const fs=require('node:fs');
module.exports=function serveChartAsset(req,res){
 const url=req.url.split('?')[0];if(url!=='/chart-worker.js'&&!/^\/charts\/shard-[0-9]\.json$/.test(url))return false;
 const f='docs'+url;if(!fs.existsSync(f)){res.writeHead(404);res.end();return true}
 res.setHeader('Content-Type',url.endsWith('.js')?'text/javascript; charset=utf-8':'application/json; charset=utf-8');res.end(fs.readFileSync(f));return true;
};
