// Live stream test: real MotionBricks frames from the sidecar -> shipped core.followSequence.
// node stream_follow.mjs --strategy=learned|oracle|none --case=walk_to_sit [--fid=thin|chunky] [--cpf=1] [--stride=1] [--tokens=12] [--dump=1]
import fs from 'fs';import os from 'os';import path from 'path';
import {pathToFileURL,fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync(arg('core','C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html'),'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_sf_'));fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore,mulberry32};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const CASES={
 walk_to_sit:{context:{clip:'walk',start:60},target:{clip:'sit_on_chair',frame:40,dx:.6},tokens:12},
 idle_to_walk:{context:{clip:'idle',start:40},target:{clip:'walk',frame:60,dx:1},tokens:10},
 walk_to_jump:{context:{clip:'walk',start:60},target:{clip:'jump_over_obstacle',frame:60,dx:1},tokens:12},
 walk_walk:{context:{clip:'walk',start:60},target:{clip:'walk',frame:100,dx:1.5},tokens:12},
};
const strategy=arg('strategy','learned'),cs=arg('case','walk_to_sit'),fid=arg('fid','thin'),cpf=+arg('cpf','1'),stride=+arg('stride','1'),dump=arg('dump','0')==='1',port=arg('port','8766');
const req={...CASES[cs],fid};if(arg('tokens'))req.tokens=+arg('tokens');
const resp=await fetch(`http://127.0.0.1:${port}/generate`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(req)});
const d=await resp.json();if(!resp.ok)throw new Error(JSON.stringify(d));
const N=28,COUNT=N**3,raw=Buffer.from(d.data,'base64');
const frames=[];for(let f=0;f<d.frames;f++)frames.push(Float32Array.from(raw.subarray(f*COUNT,(f+1)*COUNT)));
const c=createCore({seed:7,dreamOracle:false,brush:true});
if(strategy==='learned'){c.reset();const kinds=['pulse','wave','noise','carve'];let k=0;for(let s=0;s<300;s++){if(s%20===0)c.inject(kinds[k++%4],{cx:8,cy:12,cz:13});c.simulate()}}
console.log(`case ${cs} fid ${fid}: ${d.frames} frames from sidecar (gen ${d.gen_ms} ms, vox ${d.vox_ms} ms); strategy ${strategy}, cyclesPerFrame ${cpf}, stride ${stride}`);
const snaps=[];const t0=Date.now();
const r=await c.followSequence(frames,{strategy,cyclesPerFrame:cpf,stride,hooks:{onFrame:(rec,tg)=>{if(dump&&rec.frame%4===0)snaps.push({frame:rec.frame,matter:Array.from(c.field,v=>v>.5?1:0),target:Array.from(tg.field,v=>v>.5?1:0)})}}});
const sec=(Date.now()-t0)/1000;
console.log(`acquire: init IoU ${r.initIoU} -> ${r.acquireIoU} in ${r.acquireCycles} cycles | follow: mean lag ${r.meanLagIoU} mean after ${r.meanAfterIoU} min ${r.minAfterIoU} p10 ${r.p10AfterIoU} | frozen-matter baseline ${r.meanFrozenIoU} | edits ${r.edits} | ${sec.toFixed(1)} s`);
const hist={};for(const p of r.per){const k=p.picked==='edit'?'edit'+p.edits:p.picked;hist[k]=(hist[k]||0)+1}
console.log('picks per frame:',JSON.stringify(hist));
console.log('afterIoU per frame:',r.per.map(p=>p.afterIoU.toFixed(2)).join(' '));
const out=path.join(here,`stream_follow_${cs}_${strategy}_${fid}_c${cpf}_s${stride}`);
fs.writeFileSync(out+'.json',JSON.stringify({case:cs,fid,strategy,cpf,stride,...{summary:{...r,per:undefined}},per:r.per},null,1));
if(dump){const buf=Buffer.alloc(snaps.length*2*COUNT);snaps.forEach((s,i)=>{buf.set(Uint8Array.from(s.matter),i*2*COUNT);buf.set(Uint8Array.from(s.target),i*2*COUNT+COUNT)});fs.writeFileSync(out+'.bin',buf);fs.writeFileSync(out+'.meta.json',JSON.stringify(snaps.map(s=>s.frame)))}
