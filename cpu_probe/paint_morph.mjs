// Ceiling test for NARROW additive actuation: world starts as pose A; each cycle applies up to K additive single-voxel actions
// (pulse where B has matter and the world does not, carve where the world has matter and B does not; width .5, strength .85),
// then 5 world steps with the drive on. No planner/imagination: the voxels come straight from the target difference (like the planner's own candidates do).
// node paint_morph.mjs [--core=file] [--fid=thin|chunky] [--K=10,40,160,1000] [--cycles=60] [--order=random|surface]
import fs from 'fs';import os from 'os';import path from 'path';
import {pathToFileURL,fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync(arg('core','C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html'),'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_paint_'));fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore,mulberry32};\n');
const {createCore,mulberry32}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));const all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const N=28,COUNT=N**3;
const fid=arg('fid','thin'),cfgName=fid==='thin'?'8cm_min1':'8cm_min1.5',cycles=+arg('cycles','60'),Ks=arg('K','10,40,160,1000').split(',').map(Number),width=+arg('width','.5'),strength=+arg('strength','.85');
const body=(clip,frame)=>Float32Array.from(all.subarray(meta.bodies.findIndex(b=>b.clip===clip&&b.frame===frame&&b.config===cfgName)*COUNT,(meta.bodies.findIndex(b=>b.clip===clip&&b.frame===frame&&b.config===cfgName)+1)*COUNT));
const PAIRS=[['walk',0,'walk',16],['walk',16,'walk',32],['sit_on_chair',0,'sit_on_chair',16],['jump_over_obstacle',0,'jump_over_obstacle',16],['jump_over_obstacle',16,'jump_over_obstacle',32],['idle',0,'walk',16],['walk',0,'sit_on_chair',16]];
const coords=id=>{const z=(id/(N*N))|0,rem=id%(N*N);return [rem%N,(rem/N)|0,z]};
console.log(`narrow additive actuation, width ${width}, strength ${strength}, ${fid}, ${cycles} cycles max (5 steps each)`);
console.log('pair'.padEnd(44),'K    IoU(A,B)  cycles->.9  final   hold100  actions');
const rows=[];
for(const [ca,fa,cb,fb] of PAIRS){
 const A=body(ca,fa),B=body(cb,fb);
 for(const K of Ks){
  const c=createCore({seed:7,dreamOracle:false});c.seedField();c.field.set(A);const rs=mulberry32(5+K);
  const init=c.iou(c.field,B);let reach=-1,acts=0,peak=init;
  for(let cy=0;cy<cycles;cy++){
   const diff=[];
   for(let z=1;z<N-1;z++)for(let y=1;y<N-1;y++)for(let x=1;x<N-1;x++){const id=(z*N+y)*N+x,a=c.field[id]>.5,b=B[id]>.5;if(a!==b)diff.push(id)}
   if(!diff.length)break;
   for(let i=diff.length-1;i>0;i--){const j=Math.floor(rs()*(i+1));[diff[i],diff[j]]=[diff[j],diff[i]]}
   let first=true;
   for(const id of diff.slice(0,K)){const [x,y,z]=coords(id);c.inject(B[id]>.5?'pulse':'carve',{cx:x,cy:y,cz:z,strength,width,additive:!first});first=false;acts++}
   for(let i=0;i<5;i++)c.simulate({learn:false,measure:false});
   const v=c.iou(c.field,B);peak=Math.max(peak,v);if(reach<0&&v>=.9)reach=cy+1;
  }
  const fin=c.iou(c.field,B);for(let i=0;i<100;i++)c.simulate({learn:false,measure:false});const hold=c.iou(c.field,B);
  const row={pair:`${ca}#${fa}->${cb}#${fb}`,K,init:+init.toFixed(3),reach,final:+fin.toFixed(3),hold:+hold.toFixed(3),actions:acts};rows.push(row);
  console.log(row.pair.padEnd(44),String(K).padEnd(5),String(row.init).padEnd(9),String(reach).padEnd(11),String(row.final).padEnd(7),String(row.hold).padEnd(8),acts);
 }
}
fs.writeFileSync(path.join(here,`paint_morph_${fid}_w${width}.json`),JSON.stringify(rows,null,1));
