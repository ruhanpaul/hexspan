import fs from'fs';import http from'http';import path from'path';import{createRequire}from'module';const rq=createRequire(import.meta.url);
const MT={'.html':'text/html','.js':'text/javascript','.json':'application/json','.wasm':'application/wasm'};
http.createServer((q,r)=>{let f=path.join('new',q.url.split('?')[0]);if(f.endsWith('/'))f+='index.html';fs.readFile(f,(e,d)=>{r.writeHead(e?404:200,{'content-type':MT[path.extname(f)]||'application/octet-stream'});r.end(d)})}).listen(8150);
const out=[];for(const[name,mod]of[['Safari 18.4','playwright'],['Newest Safari','pwn']]){const b=await rq(mod).webkit.launch();
  for(const cores of[2,3,4]){let bad=0,why='';const N=16;for(let k=0;k<N;k++){const c=await b.newContext({viewport:{width:390,height:700}});await c.addInitScript(n=>Object.defineProperty(navigator,'hardwareConcurrency',{get:()=>n}),cores);const p=await c.newPage();let dead=false;p.on('crash',()=>dead=true);
      try{p.setDefaultTimeout(15000);await p.goto('http://127.0.0.1:8150/');await p.click('#labNew');await p.fill('#lText','11x11 swap: c2 f6');await p.click('#lLoad');await p.click('#nav [data-g=last]');await p.waitForSelector('#lines .ln');for(const g of['prev','next','prev','next']){await p.waitForTimeout(500);await p.click(`#nav [data-g=${g}]`)}await p.waitForTimeout(900);await p.innerText('#verd')}catch(e){bad++;why=(dead?'crash ':'')+String(e.message).split('\n')[0].slice(0,70)}
      try{await c.close()}catch{}}
    out.push(`${name} ${b.version()} ${cores-1} worker(s): ${bad} failed of ${N} ${why}`);console.log(out.at(-1))}
  try{await b.close()}catch{}}
fs.mkdirSync('shots',{recursive:true});fs.writeFileSync('shots/report.txt',out.join('\n')+'\n');process.exit(0);
