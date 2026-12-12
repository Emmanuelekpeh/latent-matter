// Footprint of a single action on body-scale structure in the v8 world (or --core=file).
// For each (type,width,strength): apply ONE action at a chosen voxel of a real thin body pose, run 5 steps with the drive, then 20 settle steps,
// and measure: intended voxel flipped, voxels added / removed in total (footprint), and how many of those are collateral (not the intended voxel).
// node granularity_test.mjs [--core=file] [--trials=24] [--clip=walk --frame=16 --cfg=8cm_min1]
import fs from 'fs';import os from 'os';import path from 'path';
import {pathToFileURL,fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync(arg('core','C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html'),'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_gran_'));fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore,mulberry32};\n');
const {createCore,mulberry32}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));const all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const N=28,COUNT=N**3,IDX=(x,y,z)=>(z*N+y)*N+x;
const clip=arg('clip','walk'),frame=+arg('frame','16'),cfgName=arg('cfg','8cm_min1'),trials=+arg('trials','24');
const bi=meta.bodies.findIndex(b=>b.clip===clip&&b.frame===frame&&b.config===cfgName);
const body=Float32Array.from(all.subarray(bi*COUNT,(bi+1)*COUNT));
const solid=i=>body[i]>.5;
const interior=(x,y,z)=>x>=2&&y>=2&&z>=2&&x<N-2&&y<N-2&&z<N-2;
const nb=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
const addable=[],removable=[];
for(let z=2;z<N-2;z++)for(let y=2;y<N-2;y++)for(let x=2;x<N-2;x++){
 const id=IDX(x,y,z);const nbS=nb.filter(([a,b,c])=>solid(IDX(x+a,y+b,z+c))).length;
 if(!solid(id)&&nbS>=1)addable.push(id);          // empty voxel touching the body (growth site)
 if(solid(id)&&nbS<=3)removable.push(id);         // body voxel on the surface / limb (erosion site)
}
const rs=mulberry32(99);const pickN=(a,k)=>{const o=[],used=new Set();while(o.length<k&&used.size<a.length){const i=Math.floor(rs()*a.length);if(!used.has(i)){used.add(i);o.push(a[i])}}return o};
const coords=id=>{const z=(id/(N*N))|0,rem=id%(N*N);return [rem%N,(rem/N)|0,z]};
const med=a=>{const s=[...a].sort((x,y)=>x-y);return s.length?s[Math.floor(s.length/2)]:0};
const WIDTHS=[.5,1,2,4,14,40],STR=[.85,1.7,3.4];
console.log(`pose ${clip}#${frame}/${cfgName} V=${body.reduce((s,v)=>s+(v>.5?1:0),0)}; ${trials} trials per cell; width = 2*sigma^2 (sigma ${WIDTHS.map(w=>Math.sqrt(w/2).toFixed(2)).join('/')} voxels)`);
console.log('type   width  str | hit%  added(med) removed(med) collateral(med) | notes');
const rows=[];
for(const type of ['pulse','carve'])for(const w of WIDTHS)for(const s of STR){
 const sites=pickN(type==='pulse'?addable:removable,trials);const hit=[],added=[],removed=[],coll=[];
 for(const id of sites){
  const c=createCore({seed:7,dreamOracle:false});c.seedField();c.field.set(body);
  const [x,y,z]=coords(id);c.inject(type,{cx:x,cy:y,cz:z,strength:s,width:w});
  for(let i=0;i<5;i++)c.simulate({learn:false,measure:false});
  for(let i=0;i<20;i++)c.simulate({learn:false,measure:false});
  let a=0,r=0;for(let j=0;j<COUNT;j++){const was=body[j]>.5,now=c.field[j]>.5;if(now&&!was)a++;if(!now&&was)r++}
  const flipped=type==='pulse'?c.field[id]>.5:c.field[id]<=.5;
  hit.push(flipped?1:0);added.push(a);removed.push(r);coll.push(Math.max(0,(a+r)-(flipped?1:0)));
 }
 const row={type,w,s,hit:+(100*hit.reduce((p,q)=>p+q,0)/hit.length).toFixed(0),added:med(added),removed:med(removed),coll:med(coll)};rows.push(row);
 console.log(`${type.padEnd(6)} ${String(w).padStart(5)} ${String(s).padStart(4)} | ${String(row.hit).padStart(4)}  ${String(row.added).padStart(9)} ${String(row.removed).padStart(11)} ${String(row.coll).padStart(15)}`);
}
fs.writeFileSync(path.join(here,`granularity_${arg('core','v8').includes('v7')?'v7':'v8'}.json`),JSON.stringify(rows,null,1));
