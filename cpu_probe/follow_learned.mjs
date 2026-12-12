// The clay follows LEARNED-generated streams (no MotionBricks at runtime): shipped core.followSequence with the learned planner.
// Reports clay-vs-learned-target IoU (tracking) and clay-vs-REAL MotionBricks frame IoU (what the whole learned pipeline actually reproduces).
// node follow_learned.mjs [--stride=2] [--cpf=2] [--only=val_301,unseen_77]
import fs from 'fs';import os from 'os';import path from 'path';
import {pathToFileURL,fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync('C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html','utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_fl_'));fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const COUNT=28**3,stride=+arg('stride','2'),cpf=+arg('cpf','2');
const index=JSON.parse(fs.readFileSync(path.join(here,'learned_out/index.json'),'utf8'));
const only=arg('only','');const list=only?index.filter(e=>only.split(',').includes(e.name)):index;
const c=createCore({seed:7,dreamOracle:false,brush:true});c.reset();{const k=['pulse','wave','noise','carve'];let i=0;for(let s=0;s<300;s++){if(s%20===0)c.inject(k[i++%4],{cx:8,cy:12,cz:13});c.simulate()}}
const load=(f,n)=>{const b=fs.readFileSync(path.join(here,'learned_out',f));const fr=[];for(let i=0;i<n;i++)fr.push(Float32Array.from(b.subarray(i*COUNT,(i+1)*COUNT)));return fr};
const rows=[];
for(const e of list){
 const learned=load(`${e.name}_learned.u8`,e.frames),real=load(`${e.name}_real.u8`,e.frames);
 const vsReal=[];let k=0;const t0=Date.now();
 const r=await c.followSequence(learned,{strategy:'learned',cyclesPerFrame:cpf,stride,hooks:{onFrame:()=>{const fi=k*stride;k++;if(fi>=4)vsReal.push(c.iou(c.field,real[fi]))}}});
 // reference: what the learned frames themselves score against the real frames at the same indices
 const ref=[];for(let fi=4;fi<e.frames;fi+=stride)ref.push(c.iou(learned[fi],real[fi]));
 const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
 const row={name:e.name,kind:e.kind,frames:r.frames,trackLearned:r.meanAfterIoU,clayVsReal:+mean(vsReal).toFixed(3),learnedVsReal:+mean(ref).toFixed(3),sec:+((Date.now()-t0)/1000).toFixed(0)};
 rows.push(row);console.log(JSON.stringify(row));
}
const mean=(a,k)=>(a.reduce((x,y)=>x+y[k],0)/a.length).toFixed(3);
for(const kind of ['val','unseen']){const s=rows.filter(r=>r.kind===kind);if(s.length)console.log(`${kind}: clay tracks the learned frames at IoU ${mean(s,'trackLearned')}; clay vs REAL MotionBricks ${mean(s,'clayVsReal')} (the learned frames themselves vs real ${mean(s,'learnedVsReal')})`)}
fs.writeFileSync(path.join(here,'follow_learned_results.json'),JSON.stringify(rows,null,1));
