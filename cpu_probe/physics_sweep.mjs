// Which physics parameters let body-scale features persist? (scratch, project untouched; overrides cfg only)
import fs from 'fs';
import os from 'os';
import path from 'path';
import {pathToFileURL, fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const html=fs.readFileSync('C:/Users/emman/Downloads/latent matter/latent_matter_ours_v7.html','utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_sw_'));
fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const N=28,COUNT=N**3,IDX=(x,y,z)=>(z*N+y)*N+x,c0=13.5;
const paint=f=>{const a=new Float32Array(COUNT);for(let z=0;z<N;z++)for(let y=0;y<N;y++)for(let x=0;x<N;x++)if(f(x,y,z))a[IDX(x,y,z)]=1;return a};
const dseg=(x,y,z)=>{const t=Math.max(0,Math.min(1,(x-(c0-10))/20));return Math.hypot(x-(c0-10)-t*20,y-c0,z-c0)};
const solid=f=>{let n=0;for(let i=0;i<COUNT;i++)if(f[i]>.5)n++;return n};
const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));const all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const pick=(clip,frame,config)=>{const i=meta.bodies.findIndex(b=>b.clip===clip&&b.frame===frame&&b.config===config);return Float32Array.from(all.subarray(i*COUNT,(i+1)*COUNT))};
const bodies=[['walk',16,'8cm_min1'],['walk',16,'8cm_min1.5'],['sit_on_chair',16,'8cm_min1.5'],['jump_over_obstacle',0,'10cm_min1.5']].map(a=>({name:a.join('/'),f:pick(...a)}));
function ratio(cfg,field,steps){const c=createCore(Object.assign({seed:7,dreamOracle:false},cfg));c.field.set(field);const V0=solid(field),init=Float32Array.from(field);
 for(let s=0;s<steps;s++)c.simulate({learn:false,measure:false});return {r:solid(c.field)/V0,iou:c.iou(c.field,init)}}
function minR(cfg,make,radii){for(const r of radii){const o=ratio(cfg,make(r),150);if(o.r>=.7&&o.r<=1.6)return r}return '>'+radii[radii.length-1]}
// baseline + grid
const combos=[{label:'baseline D.06 th.417 wNon.06',cfg:{}}];
for(const D of [.06,.03,.015])for(const th of [.417,.3])for(const wNon of [.06,0])if(!(D===.06&&th===.417&&wNon===.06))combos.push({label:`D${D} th${th} wNon${wNon}`,cfg:{diffusion:D,threshold:th,wNon}});
console.log('combo'.padEnd(30),'minSphereR','minBarR  ','bodies: ratio@150 / IoU@150 (V0)');
for(const cb of combos){
 const sR=minR(cb.cfg,r=>paint((x,y,z)=>Math.hypot(x-c0,y-c0,z-c0)<=r),[1.5,2,2.5,3,4,5,6,7,8]);
 const bR=minR(cb.cfg,r=>paint((x,y,z)=>dseg(x,y,z)<=r),[1,1.5,2,2.5,3,4,5]);
 const bs=bodies.map(b=>{const o=ratio(cb.cfg,b.f,150);return `${o.r.toFixed(2)}/${o.iou.toFixed(2)}`});
 // big sphere stability (must not run away): r=8 ratio at 150
 const big=ratio(cb.cfg,paint((x,y,z)=>Math.hypot(x-c0,y-c0,z-c0)<=8),150).r;
 console.log(cb.label.padEnd(30),String(sR).padEnd(10),String(bR).padEnd(8),bs.join('  '),' | big r8 ratio',big.toFixed(2));
}
