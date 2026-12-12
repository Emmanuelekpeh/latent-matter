// Parameter search for a "fine-scale world": body-scale poses must be stable states, the world must stay responsive.
// node world_search.mjs --part=i/n [--core=path.html] [--out=file.jsonl]       (grid screen, parts run in parallel)
// node world_search.mjs --eval='{"diffusion":.01,...}' [--steps=400]             (full evaluation of one parameter set)
// The core is read from an HTML file (default: v7); all parameters are plain cfg overrides of createCore.
import fs from 'fs';
import os from 'os';
import path from 'path';
import {pathToFileURL, fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync(arg('core','C:/Users/emman/Downloads/latent matter/latent_matter_ours_v7.html'),'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_ws_'));
fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const N=28,COUNT=N**3,IDX=(x,y,z)=>(z*N+y)*N+x,c0=13.5;
const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));const all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const body=(clip,frame,config)=>{const i=meta.bodies.findIndex(b=>b.clip===clip&&b.frame===frame&&b.config===config);return Float32Array.from(all.subarray(i*COUNT,(i+1)*COUNT))};
const paint=f=>{const a=new Float32Array(COUNT);for(let z=0;z<N;z++)for(let y=0;y<N;y++)for(let x=0;x<N;x++)if(f(x,y,z))a[IDX(x,y,z)]=1;return a};
const solid=f=>{let n=0;for(let i=0;i<COUNT;i++)if(f[i]>.5)n++;return n};
const base={seed:7,dreamOracle:false};
const mk=cfg=>createCore(Object.assign({},base,cfg));
function hold(cfg,field,steps,mid){ // free-run a painted field; returns ratio and raw IoU with the start, at mid and at steps
 const c=mk(cfg);c.field.set(field);const init=Float32Array.from(field),V0=solid(init),o={V0};
 for(let s=1;s<=steps;s++){c.simulate({learn:false,measure:false});if(s===mid){o.rMid=solid(c.field)/V0;o.iouMid=c.iou(c.field,init)}}
 o.r=solid(c.field)/V0;o.iou=c.iou(c.field,init);return o;
}
const POSES={thin:[['walk',16,'8cm_min1'],['sit_on_chair',16,'8cm_min1'],['jump_over_obstacle',0,'8cm_min1'],['idle',0,'8cm_min1'],['walk',32,'8cm_min1'],['walk',0,'8cm_min1']],
             chunky:[['walk',16,'8cm_min1.5'],['sit_on_chair',16,'8cm_min1.5'],['jump_over_obstacle',0,'8cm_min1.5'],['idle',0,'8cm_min1.5'],['walk',32,'8cm_min1.5'],['walk',0,'8cm_min1.5']]};
const okHold=h=>h.r>=.8&&h.r<=1.25&&h.iou>=.8;
function worldGates(cfg){ // the v6 world gates (same definitions as latent_matter_v6_tests.mjs section 7/8)
 const g=mk(cfg);g.reset();const s0=g.fieldStats(g.field).solidFrac;
 for(let i=0;i<200;i++)g.simulate({learn:false,measure:false});const s1=g.fieldStats(g.field).solidFrac;
 for(let i=0;i<400;i++)g.simulate({learn:false,measure:false});const s2=g.fieldStats(g.field).solidFrac;
 const n=mk(cfg);n.reset();n.field.fill(0);n.inject('pulse');for(let i=0;i<80;i++)n.simulate({learn:false,measure:false});const ns=n.fieldStats(n.field).solidFrac;
 const c=mk(cfg);c.reset();const b=c.fieldStats(c.field).solidFrac;c.inject('carve',{cx:8,cy:12,cz:13,strength:1.5});for(let i=0;i<40;i++)c.simulate({learn:false,measure:false});const a=c.fieldStats(c.field).solidFrac;
 return {seed200:[s0,s1],persist:s1>=.75*s0&&s1<=2*s0&&s1>.01,drift600:s2>=.5*s0&&s2<=2.5*s0,s2,nucleate:ns>=.003,ns,carve:a<=.8*b,carveRatio:a/b};
}
function hiddenShares(cfg){ // share of the step magnitude carried by each hidden term (record only: pose stability wins)
 const c=mk(cfg);c.reset();
 for(let s=0;s<40;s++){if(s%10===0)c.inject('pulse',{cx:8+s/2,cy:12,cz:13,strength:1.2});c.simulate({learn:false,measure:false})}
 const rms={diff:0,react:0,drive:0,adv:0,non:0};let n=0;
 for(let z=1;z<N-1;z++)for(let y=1;y<N-1;y++)for(let x=1;x<N-1;x++){const t=c.trueTerms(c.field,x,y,z,c.drive[c.IDX(x,y,z)],c.temp);for(const k of Object.keys(rms))rms[k]+=t[k]*t[k];n++}
 for(const k of Object.keys(rms))rms[k]=Math.sqrt(rms[k]/n);
 const tot=Math.sqrt(Object.values(rms).reduce((s,v)=>s+v*v,0));
 let dT=0;for(let z=1;z<N-1;z++)for(let y=1;y<N-1;y++)for(let x=1;x<N-1;x++){const id=c.IDX(x,y,z),v=c.field[id];dT+=(c.cfg.reactRate*c.cfg.wTemp*c.temp[id]*v*(1-v)*(v-c.cfg.threshold))**2}
 return {adv:+(rms.adv/tot).toFixed(3),non:+(rms.non/tot).toFixed(3),temp:+(Math.sqrt(dT/n)/tot).toFixed(3)};
}
function screen(cfg){
 const R={cfg};
 const w=body(...POSES.chunky[0]);R.chunky0=hold(cfg,w,150,40);
 if(R.chunky0.iou<.5){R.stage=1;return R} // hopeless: stop early
 R.thin0=hold(cfg,body(...POSES.thin[0]),150,40);
 R.sphere8=hold(cfg,paint((x,y,z)=>Math.hypot(x-c0,y-c0,z-c0)<=8),150,40);
 R.sphere5=hold(cfg,paint((x,y,z)=>Math.hypot(x-c0,y-c0,z-c0)<=5),150,40);
 R.stage=2;return R;
}
function full(cfg,steps){
 const R={cfg,steps,gates:worldGates(cfg),hidden:hiddenShares(cfg),thin:[],chunky:[]};
 for(const k of ['thin','chunky'])for(const p of POSES[k]){const h=hold(cfg,body(...p),steps,Math.min(150,steps));R[k].push({pose:p.join('/'),...Object.fromEntries(Object.entries(h).map(([a,b])=>[a,+b.toFixed(3)])),ok:okHold(h)})}
 R.sphere8=hold(cfg,paint((x,y,z)=>Math.hypot(x-c0,y-c0,z-c0)<=8),steps,150);
 R.sphere5=hold(cfg,paint((x,y,z)=>Math.hypot(x-c0,y-c0,z-c0)<=5),steps,150);
 R.sphere3=hold(cfg,paint((x,y,z)=>Math.hypot(x-c0,y-c0,z-c0)<=3),steps,150);
 R.summary={thinOK:R.thin.filter(x=>x.ok).length+'/'+R.thin.length,chunkyOK:R.chunky.filter(x=>x.ok).length+'/'+R.chunky.length,
  gatesOK:R.gates.persist&&R.gates.drift600&&R.gates.nucleate&&R.gates.carve,sphereStable:[R.sphere8,R.sphere5,R.sphere3].map(s=>s.r>=.8&&s.r<=1.25)};
 return R;
}
function activity(cfg){ // mean |dv| per step in the 10 steps after a pulse on the seeded world (is anything actually happening?)
 const c=mk(cfg);c.reset();c.inject('pulse',{cx:14,cy:14,cz:14,strength:1.2});let tot=0;
 for(let s=0;s<10;s++){const p=Float32Array.from(c.field);c.simulate({learn:false,measure:false});let d=0;for(let i=0;i<COUNT;i++)d+=Math.abs(c.field[i]-p[i]);tot+=d/COUNT}
 return +(tot/10).toExponential(2);
}
function stage2(cfg){
 const R={cfg,gates:worldGates(cfg),hidden:hiddenShares(cfg),activity:activity(cfg)};
 R.chunky400=hold(cfg,body(...POSES.chunky[0]),400,150);R.thin400=hold(cfg,body(...POSES.thin[0]),400,150);
 return R;
}
if(arg('stage2')){
 const [qi,qn]=arg('part','0/1').split('/').map(Number);
 const list=fs.readFileSync(arg('stage2'),'utf8').trim().split('\n').map(l=>JSON.parse(l));
 const out=arg('out',path.join(here,`world_s2_part${qi}.jsonl`));fs.writeFileSync(out,'');
 list.forEach((cfg,k)=>{if(k%qn===qi)fs.appendFileSync(out,JSON.stringify(stage2(cfg))+'\n')});
 process.exit(0);
}
if(arg('eval')){
 const cfg=JSON.parse(arg('eval'));const R=full(cfg,+arg('steps','400'));
 console.log(JSON.stringify(R,null,1));process.exit(0);
}
const [pi,pn]=arg('part','0/1').split('/').map(Number);
const grid=[];
for(const D of [.004,.008,.015,.03])for(const th of [.5,.47,.44])for(const K of [1,.5])for(const wNon of [0,.015,.04])for(const wAdv of [0,.04,.15])grid.push({diffusion:D,threshold:th,reactRate:K,wNon,wAdv});
const out=arg('out',path.join(here,`world_search_part${pi}.jsonl`));fs.writeFileSync(out,'');
let i=0;const t0=Date.now();
for(const cfg of grid){
 if(i++%pn!==pi)continue;
 const R=screen(cfg);fs.appendFileSync(out,JSON.stringify(R)+'\n');
}
console.log('part',pi,'done',((Date.now()-t0)/1000).toFixed(0),'s');

