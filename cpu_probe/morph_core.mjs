// Morph test through the SHIPPED planner: core.planStep with voxel-edit candidates (cfg.brush) on real MotionBricks poses.
// node morph_core.mjs --strategy=none|random|learned|oracle [--fid=thin|chunky] [--cycles=16] [--brush=1|0] [--brushMax=64] [--pairs=0,1,..] [--core=file]
import fs from 'fs';import os from 'os';import path from 'path';
import {pathToFileURL,fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync(arg('core','C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html'),'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_mc_'));fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore,mulberry32};\n');
const {createCore,mulberry32}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));const all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const N=28,COUNT=N**3,strategy=arg('strategy','learned'),fid=arg('fid','thin'),cycles=+arg('cycles','16'),brush=arg('brush','1')==='1',brushMax=+arg('brushMax','64');
const cfgName=fid==='thin'?'8cm_min1':'8cm_min1.5';
const body=(clip,frame)=>{const i=meta.bodies.findIndex(b=>b.clip===clip&&b.frame===frame&&b.config===cfgName);return Float32Array.from(all.subarray(i*COUNT,(i+1)*COUNT))};
const PAIRS=[['walk',0,'walk',16],['walk',16,'walk',32],['sit_on_chair',0,'sit_on_chair',16],['jump_over_obstacle',0,'jump_over_obstacle',16],['jump_over_obstacle',16,'jump_over_obstacle',32],['idle',0,'walk',16],['walk',0,'sit_on_chair',16]];
const pairIdx=arg('pairs',PAIRS.map((_,i)=>i).join(',')).split(',').map(Number);
const c=createCore({seed:7,dreamOracle:false,brush,brushMax});
if(strategy==='learned'){c.reset();const kinds=['pulse','wave','noise','carve'];let k=0;for(let s=0;s<300;s++){if(s%20===0)c.inject(kinds[k++%4],{cx:8,cy:12,cz:13});c.simulate()}}
console.log(`core.planStep, strategy ${strategy}, ${fid}, brush ${brush} (max ${brushMax}/cycle), ${cycles} cycles x ${c.cfg.sculptSteps} steps`);
console.log('pair'.padEnd(44),'IoU(A,B)  peak   track  hold20  edits  sec   picks');
const rows=[];
for(const pi of pairIdx){
 const [ca,fa,cb,fb]=PAIRS[pi];const A=body(ca,fa),B=body(cb,fb);const t0=Date.now();
 const target=c.customTarget(B,`${cb}#${fb}`);c.seedField();c.field.set(A);const rs=mulberry32(77+pi);
 const init=c.iou(c.field,B),trace=[],picks=[];let edits=0;
 for(let i=0;i<cycles;i++){const r=c.planStep(target,strategy,.85,rs);trace.push(+r.iou.toFixed(3));edits+=r.edits;picks.push(r.picked==='edit'?'e'+r.edits:r.picked[0]+(r.width||''))}
 const peak=Math.max(...trace),tail=trace.slice(-4),track=tail.reduce((a,b)=>a+b,0)/4;
 for(let i=0;i<20;i++)c.simulate({learn:false,measure:false});
 const hold=c.iou(c.field,B),row={pair:`${ca}#${fa}->${cb}#${fb}`,init:+init.toFixed(3),peak,track:+track.toFixed(3),hold:+hold.toFixed(3),edits,sec:+((Date.now()-t0)/1000).toFixed(1),trace,picks};rows.push(row);
 console.log(row.pair.padEnd(44),String(row.init).padEnd(9),String(peak).padEnd(6),String(row.track).padEnd(6),String(row.hold).padEnd(7),String(edits).padEnd(6),String(row.sec).padEnd(5),picks.join(' '));
}
const mean=k=>(rows.reduce((s,r)=>s+r[k],0)/rows.length).toFixed(3);
console.log(`MEAN init ${mean('init')} peak ${mean('peak')} track ${mean('track')} hold ${mean('hold')}`);
fs.writeFileSync(path.join(here,`morph_core_${strategy}_${fid}_b${brush?1:0}.json`),JSON.stringify(rows,null,1));
