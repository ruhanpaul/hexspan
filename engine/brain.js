/* Hexspan engine worker. One worker owns the search tree; any others only run the network for it. */
let X,mem,up=null,helpers=[],job=0,G=null,n=0,busy=false;
const tick=new MessageChannel();tick.port1.onmessage=()=>step();
const half=h=>{const e=h>>10&31,f=h&1023,s=h&32768?-1:1;return e===0?s*f*2**-24:s*(1+f/1024)*2**(e-15)};
async function init(d){
  let m,kind=0;for(const w of d.wasm){try{m=await WebAssembly.compile(w);break}catch{kind++}}
  X=(await WebAssembly.instantiate(m,{})).exports;mem=X.memory;
  const a=new Uint16Array(d.net),w=new Float32Array(mem.buffer,X.weights(),a.length);for(let i=0;i<a.length;i++)w[i]=half(a[i]);
  if(X.loadnet()!==a.length)throw Error('network file does not match the engine');
  X.cfg(1.3,.25,48,(Math.random()*2**31|1));const t=performance.now();U8(X.inb(),121).fill(0);X.net(11);X.net(11);postMessage({t:'ready',kind,ms:(performance.now()-t)/2,mb:mem.buffer.byteLength/2**20})}
const U8=(p,l)=>new Uint8Array(mem.buffer,p,l),F=(p,l)=>new Float32Array(mem.buffer,p,l);
/* helper side: evaluate boards sent by the search worker */
function serve(e){const{b,id,job:j,n}=e.data;U8(X.inb(),n*n).set(b);X.net(n);const p=F(X.outp(),n*n).slice();up.postMessage({id,job:j,p,v:X.outv()},[p.buffer])}
/* search side */
function answer(h,e){h.free=true;const d=e.data;if(G&&d.job===job){F(X.outp(),n*n).set(d.p);X.fin(d.id,d.v)}if(G&&!busy)step()}
/* tiles still needed to join both sides if the opponent never answered */
const D6=[[1,0],[0,1],[-1,1],[-1,0],[0,-1],[1,-1]];
function need(b,s){const d=new Int16Array(n*n).fill(999),cost=c=>b[c]===0?1:b[c]===s+1?0:999,Q=[[],[]];let best=999;
  for(let i=0;i<n;i++){const c=s?i*n:i,k=cost(c);if(k<d[c]){d[c]=k;Q[k].push(c)}}
  for(let v=0;v<n*n&&(Q[v]?.length||Q[v+1]?.length);v++){Q[v+1]??=[];for(let i=0;i<Q[v].length;i++){const c=Q[v][i];if(d[c]!==v)continue;const q=c/n|0,r=c%n;if((s?r:q)===n-1)return v;
    for(const[a,e]of D6){const x=q+a,y=r+e;if(x<0||y<0||x>=n||y>=n)continue;const m=x*n+y,k=v+cost(m);if(k<d[m]){d[m]=k;(Q[k]??=[]).push(m)}}}}
  return best}
/* when already winning, take the quickest certain route instead of any winning move */
function quick(mv,value){const s=G.side,b=G.board.slice(),sure=[];
  for(let c=0;c<n*n;c++)if(!b[c]){b[c]=s+1;U8(X.rb(),n*n).set(b);X.setpos(n,1-s);if(X.chain(s))return c;if(X.sure(s))sure.push([c,need(b,s)]);b[c]=0}
  let L=sure;if(!L.length){if(value<.94||mv[0].d)return mv[0].m;const top=mv[0];L=mv.filter(x=>x.d>=0&&(top.n?x.n&&x.v>=top.v-.015&&x.n>=top.n*.25:x.p>=top.p*.4)).map(x=>{b[x.m]=s+1;const k=need(b,s);b[x.m]=0;return[x.m,k]})}
  const order=new Map(mv.map((x,i)=>[x.m,i]));L.sort((x,y)=>x[1]-y[1]||(order.get(x[0])??999)-(order.get(y[0])??999));return L[0]?.[0]??mv[0].m}
function report(done){
  const k=X.stats(),s=F(X.statp(),k*5),mv=[];for(let i=0;i<k;i++)mv.push({m:s[i*5],n:s[i*5+1],v:s[i*5+2],p:s[i*5+3],d:s[i*5+4]});
  const sc=x=>x.d>0?1e9+x.n:x.d<0?-1e6+x.n:x.n+x.p;mv.sort((a,b)=>sc(b)-sc(a));
  const lines=mv.slice(0,G.lines||1).map(x=>{const l=X.pv(x.m);return[...new Uint16Array(mem.buffer,X.pvp(),l)]});
  const out={t:done?'done':'info',id:G.id,visits:X.visits(),value:X.value(),status:X.status(),moves:mv.slice(0,G.top||400),lines};if(done&&G.finish&&mv.length&&(out.status>0||out.value>.85))out.quick=quick(mv,out.value);postMessage(out);G.last=performance.now()}
function step(){
  busy=false;if(!G)return;
  const t=performance.now();
  if(X.status()||X.visits()>=G.visits||t-G.t0>=G.ms||X.visits()>32000){report(true);G=null;job++;return}
  for(const h of helpers)if(h.free){let r=0,c=0;while((r=X.sel())===0&&++c<200);if(r!==1)break;h.free=false;const b=U8(X.inb(),n*n).slice();h.port.postMessage({b,id:X.leaf(),job,n},[b.buffer])}
  if(X.status()){busy=true;tick.port2.postMessage(0);return}
  const r=X.sel();if(r===1){const id=X.leaf();X.net(n);X.fin(id,X.outv())}
  if(G.every&&t-G.last>G.every&&X.visits()>1)report(false);
  if(r<0&&helpers.some(h=>!h.free)&&!X.status())return; // wait for a helper to answer
  busy=true;tick.port2.postMessage(0)}
onmessage=async e=>{const d=e.data;
  if(d.t==='init')try{await init(d)}catch(x){postMessage({t:'fail',why:String(x)})}
  if(d.t==='up'){up=d.port;up.onmessage=serve}
  if(d.t==='helper'){const h={port:d.port,free:true};h.port.onmessage=e=>answer(h,e);helpers.push(h)}
  if(d.t==='go'){job++;n=d.n;U8(X.rb(),n*n).set(d.board);X.setpos(n,d.side);G={...d,t0:performance.now(),last:performance.now()};if(!busy)step()}
  if(d.t==='stop'){if(G){report(true);G=null;job++}}};
