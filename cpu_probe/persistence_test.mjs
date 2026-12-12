// Do voxelized MotionBricks bodies persist in the Latent Matter simulator when free-run? (scratch test, project untouched)
// node persistence_test.mjs [path-to-core-html]
import fs from 'fs';
import os from 'os';
import path from 'path';
import {pathToFileURL, fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const htmlPath=process.argv[2]||'C:/Users/emman/Downloads/latent matter/latent_matter_ours_v7.html';
const html=fs.readFileSync(htmlPath,'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_pers_'));
fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);

const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));
const COUNT=meta.N**3, all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const N=meta.N, IDX=(x,y,z)=>(z*N+y)*N+x;
const items=meta.bodies.map((b,i)=>({...b,name:`${b.clip}#${b.frame}/${b.config}`,field:Float32Array.from(all.subarray(i*COUNT,(i+1)*COUNT))}));
const paint=(inside)=>{const f=new Float32Array(COUNT);for(let z=0;z<N;z++)for(let y=0;y<N;y++)for(let x=0;x<N;x++)if(inside(x,y,z))f[IDX(x,y,z)]=1;return f};
const ctr=13.5;
const dseg=(x,y,z,a,b)=>{const ab=[b[0]-a[0],b[1]-a[1],b[2]-a[2]],ap=[x-a[0],y-a[1],z-a[2]];const t=Math.max(0,Math.min(1,(ap[0]*ab[0]+ap[1]*ab[1]+ap[2]*ab[2])/(ab[0]**2+ab[1]**2+ab[2]**2)));return Math.hypot(x-a[0]-t*ab[0],y-a[1]-t*ab[1],z-a[2]-t*ab[2])};
const controls=[
 {name:'control: sphere r=8 (V~2100)',field:paint((x,y,z)=>Math.hypot(x-ctr,y-ctr,z-ctr)<=8)},
 {name:'control: sphere r=4.5 (body-sized V~380)',field:paint((x,y,z)=>Math.hypot(x-ctr,y-ctr,z-ctr)<=4.5)},
 {name:'control: bar r=2.0 len 16',field:paint((x,y,z)=>dseg(x,y,z,[ctr-8,ctr,ctr],[ctr+8,ctr,ctr])<=2.0)},
 {name:'control: bar r=1.0 len 16',field:paint((x,y,z)=>dseg(x,y,z,[ctr-8,ctr,ctr],[ctr+8,ctr,ctr])<=1.0)},
 {name:'control: bar r=3.0 len 16',field:paint((x,y,z)=>dseg(x,y,z,[ctr-8,ctr,ctr],[ctr+8,ctr,ctr])<=3.0)},
];
const CHECK=[0,10,20,40,80,150];
const solid=f=>{let n=0;for(let i=0;i<COUNT;i++)if(f[i]>.5)n++;return n};
function iouShift(a,b){ // best IoU over integer translations of a within +-4 (matter may drift as a whole)
 const pa=[],setB=new Uint8Array(COUNT);let nb=0;
 for(let z=0;z<N;z++)for(let y=0;y<N;y++)for(let x=0;x<N;x++){const id=IDX(x,y,z);if(a[id]>.5)pa.push([x,y,z]);if(b[id]>.5){setB[id]=1;nb++}}
 if(!pa.length&&!nb)return 1;let best=0;
 for(let dz=-4;dz<=4;dz++)for(let dy=-4;dy<=4;dy++)for(let dx=-4;dx<=4;dx++){
  let inter=0;for(const [x,y,z] of pa){const X=x+dx,Y=y+dy,Z=z+dz;if(X>=0&&Y>=0&&Z>=0&&X<N&&Y<N&&Z<N&&setB[IDX(X,Y,Z)])inter++}
  const u=pa.length+nb-inter;best=Math.max(best,u?inter/u:1);
 }
 return best;
}
const snaps={};
const rows=[];
const T0=Date.now();
for(const it of [...controls,...items]){
 const c=createCore({seed:7,dreamOracle:false});c.field.set(it.field);
 const init=Float32Array.from(c.field), V0=solid(init), tr=[];
 const s0=c.signature(c.field);
 let step=0;
 for(const t of CHECK){
  while(step<t){c.simulate({learn:false,measure:false});step++}
  const sg=c.signature(c.field), V=solid(c.field);
  tr.push({t,V,ratio:+(V/V0).toFixed(2),b0:sg.b0,b1:sg.b1,iou:+c.iou(c.field,init).toFixed(2),iouShift:t===0?1:+iouShift(c.field,init).toFixed(2)});
  if(t===40||t===150){snaps[it.name+'@'+t]=Array.from(c.field,v=>v>.5?1:0)}
 }
 snaps[it.name+'@0']=Array.from(init);
 rows.push({name:it.name,clip:it.clip,frame:it.frame,config:it.config,V0,topo0:[s0.b0,s0.b1,s0.b2].join(','),tr});
}
console.log('simulated',rows.length,'shapes x',CHECK[CHECK.length-1],'steps in',((Date.now()-T0)/1000).toFixed(0),'s');
const pad=(s,n)=>String(s).padEnd(n);
console.log(pad('shape',44),pad('V0',5),pad('topo0',6),'ratio@40  ratio@150  IoU@40  shiftIoU@40  IoU@150  shiftIoU@150  topo@150');
for(const r of rows){
 const a=r.tr.find(x=>x.t===40),b=r.tr.find(x=>x.t===150);
 console.log(pad(r.name,44),pad(r.V0,5),pad(r.topo0,6),pad(a.ratio,9),pad(b.ratio,10),pad(a.iou,7),pad(a.iouShift,12),pad(b.iou,8),pad(b.iouShift,13),b.b0+','+b.b1);
}
// aggregate per config (bodies only)
const byCfg={};
for(const r of rows.filter(r=>r.config)){const a=r.tr.find(x=>x.t===40),b=r.tr.find(x=>x.t===150);(byCfg[r.config]??=[]).push({a,b,V0:r.V0,r})}
console.log('\nPER CONFIG (median over poses): V0 | ratio@40 | ratio@150 | shiftIoU@40 | shiftIoU@150 | survive(150: V>=50% of V0 and shiftIoU>=0.5)');
const med=v=>{const s=[...v].sort((x,y)=>x-y);return s[s.length>>1]};
for(const [k,v] of Object.entries(byCfg)){
 const surv=v.filter(x=>x.b.ratio>=.5&&x.b.iouShift>=.5).length;
 console.log(pad(k,13),pad(med(v.map(x=>x.V0)),5),pad(med(v.map(x=>x.a.ratio)).toFixed(2),9),pad(med(v.map(x=>x.b.ratio)).toFixed(2),10),pad(med(v.map(x=>x.a.iouShift)).toFixed(2),12),pad(med(v.map(x=>x.b.iouShift)).toFixed(2),13),surv+'/'+v.length);
}
fs.writeFileSync(path.join(here,'persistence_results.json'),JSON.stringify(rows,null,1));
fs.writeFileSync(path.join(here,'persistence_snaps.json'),JSON.stringify({N,snaps}));
console.log('wrote persistence_results.json, persistence_snaps.json');
