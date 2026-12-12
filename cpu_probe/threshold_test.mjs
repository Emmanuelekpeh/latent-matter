// Smallest sphere / thickest-needed bar that the Latent Matter simulator sustains when free-run (scratch, project untouched)
import fs from 'fs';
import os from 'os';
import path from 'path';
import {pathToFileURL} from 'url';
const html=fs.readFileSync(process.argv[2]||'C:/Users/emman/Downloads/latent matter/latent_matter_ours_v7.html','utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_thr_'));
fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const N=28,COUNT=N**3,IDX=(x,y,z)=>(z*N+y)*N+x,c0=13.5;
const paint=f=>{const a=new Float32Array(COUNT);for(let z=0;z<N;z++)for(let y=0;y<N;y++)for(let x=0;x<N;x++)if(f(x,y,z))a[IDX(x,y,z)]=1;return a};
const dseg=(x,y,z,a,b)=>{const ab=[b[0]-a[0],0,0],t=Math.max(0,Math.min(1,(x-a[0])/ab[0]));return Math.hypot(x-a[0]-t*ab[0],y-a[1],z-a[2])};
const solid=f=>{let n=0;for(let i=0;i<COUNT;i++)if(f[i]>.5)n++;return n};
function run(field,steps){const c=createCore({seed:7,dreamOracle:false});c.field.set(field);const V0=solid(c.field);const out={V0};
 for(let s=1;s<=steps;s++){c.simulate({learn:false,measure:false});if(s===40)out.r40=+(solid(c.field)/V0).toFixed(2);}
 out.r150=+(solid(c.field)/V0).toFixed(2);return out}
console.log('SPHERES (radius: V0, ratio@40, ratio@150)');
for(const r of [4.5,5.5,6,6.5,7,7.5,8,9,10])console.log(' r='+r,JSON.stringify(run(paint((x,y,z)=>Math.hypot(x-c0,y-c0,z-c0)<=r),150)));
console.log('BARS length 20, radius r');
for(const r of [3,3.5,4,4.5,5,6])console.log(' r='+r,JSON.stringify(run(paint((x,y,z)=>dseg(x,y,z,[c0-10,c0,c0],[c0+10,c0,c0])<=r),150)));
console.log('FLAT SLAB 20x20 thickness t (full thickness in voxels)');
for(const t of [2,3,4,6])console.log(' t='+t,JSON.stringify(run(paint((x,y,z)=>Math.abs(x-c0)<=10&&Math.abs(y-c0)<=10&&Math.abs(z-c0)<=t/2),150)));
