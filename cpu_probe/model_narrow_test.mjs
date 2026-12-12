// Does the LEARNED model predict the effect of narrow multi-voxel edits on a body pose? (frozen learner, trained like the eval protocol)
// For pairs (A,B): pick K voxels of the A->B difference, apply them as additive width-.5 drives for 5 steps then 20 settle steps,
// in the TRUE dynamics and in the learned model; compare predicted vs true solid masks (IoU) and vs the "nothing happens" guess (IoU(A, true)).
// node model_narrow_test.mjs [--core=file] [--train=300|2000] [--K=10,40,160] [--width=.5] [--fid=thin]
import fs from 'fs';import os from 'os';import path from 'path';
import {pathToFileURL,fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync(arg('core','C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html'),'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_mn_'));fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore,mulberry32};\n');
const {createCore,mulberry32}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));const all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const N=28,COUNT=N**3,width=+arg('width','.5'),strength=+arg('strength','.85'),fid=arg('fid','thin'),cfgName=fid==='thin'?'8cm_min1':'8cm_min1.5';
const Ks=arg('K','10,40,160').split(',').map(Number),trainSteps=+arg('train','300');
const idx=(clip,frame)=>meta.bodies.findIndex(b=>b.clip===clip&&b.frame===frame&&b.config===cfgName);
const body=(clip,frame)=>{const i=idx(clip,frame);return Float32Array.from(all.subarray(i*COUNT,(i+1)*COUNT))};
const PAIRS=[['walk',0,'walk',16],['walk',16,'walk',32],['jump_over_obstacle',0,'jump_over_obstacle',16],['idle',0,'walk',16],['walk',0,'sit_on_chair',16]];
const coords=id=>{const z=(id/(N*N))|0,rem=id%(N*N);return [rem%N,(rem/N)|0,z]};
const maskIoU=(a,b)=>{let i=0,u=0;for(let z=1;z<N-1;z++)for(let y=1;y<N-1;y++)for(let x=1;x<N-1;x++){const id=(z*N+y)*N+x,p=a[id]>.5,q=b[id]>.5;if(p&&q)i++;if(p||q)u++}return u?i/u:1};
const dr=(sites,sign)=>{const d=new Float32Array(COUNT);for(const [id,sg] of sites){const [cx,cy,cz]=coords(id);for(let z=Math.max(1,cz-3);z<=Math.min(N-2,cz+3);z++)for(let y=Math.max(1,cy-3);y<=Math.min(N-2,cy+3);y++)for(let x=Math.max(1,cx-3);x<=Math.min(N-2,cx+3);x++){const d2=(x-cx)**2+(y-cy)**2+(z-cz)**2;d[(z*N+y)*N+x]+=sg*strength*Math.exp(-d2/width)}}return d};
const c=createCore({seed:7,dreamOracle:false});c.reset();
const kinds=['pulse','wave','noise','carve'];let k=0;
for(let s=0;s<trainSteps;s++){if(s%20===0)c.inject(kinds[k++%4],{cx:8,cy:12,cz:13});c.simulate()}
console.log(`learner trained ${trainSteps} steps on the eval-protocol interventions only (wide actions). narrow edits are unseen. width ${width}, ${fid}`);
console.log('pair'.padEnd(34),'K    IoU(pred,true)  IoU(nothing,true)  true-changed voxels');
const rs=mulberry32(11);
for(const [ca,fa,cb,fb] of PAIRS){
 const A=body(ca,fa),B=body(cb,fb);
 const diff=[];for(let z=1;z<N-1;z++)for(let y=1;y<N-1;y++)for(let x=1;x<N-1;x++){const id=(z*N+y)*N+x;if((A[id]>.5)!==(B[id]>.5))diff.push(id)}
 for(const K of Ks){
  const rr=[];
  for(let rep=0;rep<4;rep++){
   const d2=diff.slice();for(let i=d2.length-1;i>0;i--){const j=Math.floor(rs()*(i+1));[d2[i],d2[j]]=[d2[j],d2[i]]}
   const sites=d2.slice(0,K).map(id=>[id,B[id]>.5?1:-1]);const drive=dr(sites);
   const T=c.trueState();T.field.set(A);T.drive=Float32Array.from(drive);T.wave=null;
   const M=c.modelState();M.field.set(A);M.drive=Float32Array.from(drive);M.wave=null;
   for(let i=0;i<25;i++){c.trueStep(T);c.modelStep(c.learners.main,M)}
   let ch=0;for(let j=0;j<COUNT;j++)if((T.field[j]>.5)!==(A[j]>.5))ch++;
   rr.push([maskIoU(M.field,T.field),maskIoU(A,T.field),ch]);
  }
  const mean=i=>rr.reduce((s,r)=>s+r[i],0)/rr.length;
  console.log(`${ca}#${fa}->${cb}#${fb}`.padEnd(34),String(K).padEnd(5),mean(0).toFixed(3).padEnd(15),mean(1).toFixed(3).padEnd(18),mean(2).toFixed(0));
 }
}
