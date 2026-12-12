// Control: follow the same sidecar stream with NO model at all: every cycle apply the largest 'mix' voxel-edit (fix up to 64 differing voxels).
// If this matches the learned planner, the learned model is not what makes following work. node stream_heuristic.mjs --case=walk_to_sit [--fid=thin] [--steps=5]
import fs from 'fs';import os from 'os';import path from 'path';
import {pathToFileURL} from 'url';
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync('C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html','utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_sh_'));fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const CASES={walk_to_sit:{context:{clip:'walk',start:60},target:{clip:'sit_on_chair',frame:40,dx:.6},tokens:12},idle_to_walk:{context:{clip:'idle',start:40},target:{clip:'walk',frame:60,dx:1},tokens:10},walk_to_jump:{context:{clip:'walk',start:60},target:{clip:'jump_over_obstacle',frame:60,dx:1},tokens:12}};
const cs=arg('case','walk_to_sit'),fid=arg('fid','thin');
const d=await (await fetch('http://127.0.0.1:8766/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...CASES[cs],fid})})).json();
const COUNT=28**3,raw=Buffer.from(d.data,'base64'),frames=[];for(let f=0;f<d.frames;f++)frames.push(Float32Array.from(raw.subarray(f*COUNT,(f+1)*COUNT)));
const c=createCore({seed:7,dreamOracle:false,brush:true});c.seedField();
const step=tg=>{const e=c.editCandidates(tg).filter(x=>x.mode==='mix'||x.mode==='grow'||x.mode==='trim');if(e.length){e.sort((a,b)=>b.k-a.k);c.applyAction(e[0])}for(let i=0;i<+arg('steps','5');i++)c.simulate({learn:false,measure:false});return e.length?e[0].k:0};
let tg=c.customTarget(frames[0],'f0',{screen:false});let acq=0;while(acq<24&&c.iou(c.field,tg.field)<.9){step(tg);acq++}
const lag=[],after=[];let edits=0;
for(let i=0;i<frames.length;i++){tg=c.customTarget(frames[i],'f'+i,{screen:false});lag.push(c.iou(c.field,tg.field));edits+=step(tg);after.push(c.iou(c.field,tg.field))}
const mean=a=>(a.reduce((x,y)=>x+y,0)/a.length).toFixed(3);
console.log(`NO-MODEL heuristic ${cs} ${fid}: acquire ${acq} cycles; mean lag ${mean(lag)} mean after ${mean(after)} min ${Math.min(...after).toFixed(3)} edits ${edits}`);
