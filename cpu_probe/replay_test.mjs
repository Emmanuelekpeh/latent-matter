// Open-loop replay ("no guides"): record the actions the GUIDED planner used to follow a real MotionBricks stream, then replay ONLY those
// actions on a fresh matter (no target field visible to the replayer; targets are used afterwards for scoring only).
// Perturbations: none | start from a different real pose | 5 body voxels removed at frame 10 | a 3x3x3 body chunk removed at frame 10.
//   node replay_test.mjs --case=walk_to_sit [--strategy=oracle|learned]
import fs from 'fs';import os from 'os';import path from 'path';
import {pathToFileURL,fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync('C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html','utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_rp_'));fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const CASES={walk_to_sit:{context:{clip:'walk',start:60},target:{clip:'sit_on_chair',frame:40,dx:.6},tokens:12},idle_to_walk:{context:{clip:'idle',start:40},target:{clip:'walk',frame:60,dx:1},tokens:10},walk_to_jump:{context:{clip:'walk',start:60},target:{clip:'jump_over_obstacle',frame:60,dx:1},tokens:12}};
const cs=arg('case','walk_to_sit'),strategy=arg('strategy','oracle');
const d=await (await fetch('http://127.0.0.1:8766/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...CASES[cs],fid:'thin'})})).json();
const COUNT=28**3,raw=Buffer.from(d.data,'base64'),frames=[];for(let f=0;f<d.frames;f++)frames.push(Float32Array.from(raw.subarray(f*COUNT,(f+1)*COUNT)));
const mk=()=>createCore({seed:7,dreamOracle:false,brush:true});
const rec=mk();if(strategy==='learned'){rec.reset();const k=['pulse','wave','noise','carve'];let i=0;for(let s=0;s<300;s++){if(s%20===0)rec.inject(k[i++%4],{cx:8,cy:12,cz:13});rec.simulate()}}
const guided=await rec.followSequence(frames,{strategy});
console.log(`recorded ${strategy} guided run on ${cs}: ${guided.frames} frames, acquire ${guided.acquireCycles} cycles, mean after IoU ${guided.meanAfterIoU}, ${guided.edits} voxel edits`);
let seedState=1234;const rnd=()=>{seedState=(Math.imul(seedState,1664525)+1013904223)>>>0;return seedState/4294967296};
const bodyIds=c=>{const ids=[];for(let id=0;id<COUNT;id++)if(c.field[id]>.5)ids.push(id);return ids};
const removeRandom=(c,n)=>{const ids=bodyIds(c);for(let k=0;k<n;k++)c.field[ids[Math.floor(rnd()*ids.length)]]=0};
const removeChunk=c=>{const ids=bodyIds(c);let sx=0,sy=0,sz=0;for(const id of ids){sx+=id%28;sy+=Math.floor(id/28)%28;sz+=Math.floor(id/784)}const cx=Math.round(sx/ids.length),cy=Math.round(sy/ids.length),cz=Math.round(sz/ids.length);let n=0;for(let z=cz-1;z<=cz+1;z++)for(let y=cy-1;y<=cy+1;y++)for(let x=cx-1;x<=cx+1;x++){const id=(z*28+y)*28+x;if(c.field[id]>.5){c.field[id]=0;n++}}return n};
function replay(label,{start,mid}){
 const c=mk();c.seedField();if(start)c.field.set(start);
 const s0=c.iou(c.field,Float32Array.from(frames[0],v=>v>.5?1:0));
 const apply=a=>{if(a.type==='edit')c.applyAction(a);else if(a.type!=='none')c.inject(a.type,{cx:a.cx,cy:a.cy,cz:a.cz,strength:a.strength,width:a.width});for(let i=0;i<c.cfg.sculptSteps;i++)c.simulate({learn:false,measure:false})};
 for(const a of guided.acqActions)apply(a);
 const ious=[];let removed=0;
 for(let i=0;i<frames.length;i++){if(mid&&i===10)removed=mid(c);for(const a of guided.per[i].actions)apply(a);ious.push(c.iou(c.field,Float32Array.from(frames[i],v=>v>.5?1:0)))}
 const mean=ious.reduce((a,b)=>a+b,0)/ious.length;
 console.log(label.padEnd(46),'start IoU',s0.toFixed(2),'| mean IoU',mean.toFixed(3),'min',Math.min(...ious).toFixed(3),'last',ious[ious.length-1].toFixed(3),'| frames 0/12/24/36/47:',[0,12,24,36,47].filter(i=>i<ious.length).map(i=>ious[i].toFixed(2)).join(' '));
}
const pose=n=>{const b=fs.readFileSync(path.join(here,'..','..','latent matter','poses',n+'.f32'));return new Float32Array(b.buffer,b.byteOffset,b.byteLength/4)};
replay('identical start, no perturbation',{});
replay('start = a different real pose (idle_0)',{start:Float32Array.from(pose('idle_0_thin'))});
replay('start = different real pose (jump_over_obstacle_16)',{start:Float32Array.from(pose('jump_over_obstacle_16_thin'))});
replay('5 random body voxels removed at frame 10',{mid:c=>(removeRandom(c,5),5)});
replay('3x3x3 body chunk removed at frame 10',{mid:c=>removeChunk(c)});
