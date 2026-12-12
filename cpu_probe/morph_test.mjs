// Morph test: can the existing action menu (pulse/carve) turn voxelized body pose A into pose B in the v8 world?
// The world starts as pose A (clean field, no drive); the target is pose B (a real MotionBricks body, same clip/fidelity).
// node morph_test.mjs --strategy=oracle|learned|random|none --cands=v8|fine --cycles=40 --pairs=0,1,2 --fid=thin|chunky --out=file.jsonl
//   --core=path.html   (default v8)       --multi=K  (apply K best actions per cycle, additive; default 1 = existing behaviour)
import fs from 'fs';
import os from 'os';
import path from 'path';
import {pathToFileURL, fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const html=fs.readFileSync(arg('core','C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html'),'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_morph_'));
fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore,mulberry32};\n');
const {createCore,mulberry32}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));const all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const N=28,COUNT=N**3;
const strategy=arg('strategy','oracle'),candMode=arg('cands','v8'),cycles=+arg('cycles','40'),fid=arg('fid','thin'),multi=+arg('multi','1'),strength=.85;
const cfgName=fid==='thin'?'8cm_min1':'8cm_min1.5';
const body=(clip,frame)=>{const i=meta.bodies.findIndex(b=>b.clip===clip&&b.frame===frame&&b.config===cfgName);if(i<0)throw new Error('no body '+clip+frame+cfgName);return Float32Array.from(all.subarray(i*COUNT,(i+1)*COUNT))};
const PAIRS=[['walk',0,'walk',16],['walk',16,'walk',32],['sit_on_chair',0,'sit_on_chair',16],['jump_over_obstacle',0,'jump_over_obstacle',16],['jump_over_obstacle',16,'jump_over_obstacle',32],['idle',0,'walk',16],['walk',0,'sit_on_chair',16]];
const pairIdx=arg('pairs',PAIRS.map((_,i)=>i).join(',')).split(',').map(Number);

function ptsOf(f){const p=[];for(let i=0;i<COUNT;i++)if(f[i]>.5)p.push(i);return p}
const coords=id=>{const z=(id/(N*N))|0,rem=id%(N*N);return [rem%N,(rem/N)|0,z]};
const mkTarget=f=>({field:f,pts:ptsOf(f),solid:ptsOf(f).length,seed:1});
const candDrive=c=>{const d=new Float32Array(COUNT),sg=c.type==='pulse'?1:-1;for(let z=1;z<N-1;z++)for(let y=1;y<N-1;y++)for(let x=1;x<N-1;x++){const d2=(x-c.cx)**2+(y-c.cy)**2+(z-c.cz)**2;d[(z*N+y)*N+x]=sg*c.strength*Math.exp(-d2/c.width)}return d};

// finer menu: up to K spread-out missing voxels / excess voxels, widths 40, 14 and 4 (sigma ~4.5, 2.6, 1.4 voxels)
function fineCandidates(c,target){
 const out=[{type:'none'}],W=[c.cfg.pulseW,14,4],strFor=w=>w===c.cfg.pulseW?strength:Math.min(2,strength*2);
 const pick=(ids,K)=>{ // farthest-point sampling over a set of voxel ids
  if(!ids.length)return [];const ch=[ids[0]],mind=new Float64Array(ids.length).fill(Infinity);
  while(ch.length<K){const l=coords(ch[ch.length-1]);let bi=-1,bv=-1;
   for(let i=0;i<ids.length;i++){const p=coords(ids[i]);const d=(p[0]-l[0])**2+(p[1]-l[1])**2+(p[2]-l[2])**2;if(d<mind[i])mind[i]=d;if(mind[i]>bv){bv=mind[i];bi=i}}
   if(bv<4)break;ch.push(ids[bi])}
  return ch;
 };
 const miss=[],excess=[];
 for(let z=1;z<N-1;z++)for(let y=1;y<N-1;y++)for(let x=1;x<N-1;x++){const id=(z*N+y)*N+x,a=c.field[id]>.5,b=target.field[id]>.5;if(b&&!a)miss.push(id);if(a&&!b)excess.push(id)}
 for(const id of pick(miss,16)){const p=coords(id);for(const w of W)out.push({type:'pulse',cx:p[0],cy:p[1],cz:p[2],width:w,strength:strFor(w)})}
 for(const id of pick(excess,16)){const p=coords(id);for(const w of W)out.push({type:'carve',cx:p[0],cy:p[1],cz:p[2],width:w,strength:strFor(w)})}
 return out;
}
function rms(c,a,b){let s=0,n=0;for(let z=1;z<N-1;z++)for(let y=1;y<N-1;y++)for(let x=1;x<N-1;x++){const id=(z*N+y)*N+x,d=a[id]-b[id];s+=d*d;n++}return Math.sqrt(s/n)}
const addDrive=(base,d)=>{const o=Float32Array.from(base);for(let i=0;i<COUNT;i++)o[i]+=d[i];return o};

function train(c){ // same online training as the eval protocol (300 steps of interventions), plus 200 steps on the start pose
 c.reset();const kinds=['pulse','wave','noise','carve'];let k=0;
 for(let s=0;s<300;s++){if(s%20===0)c.inject(kinds[k++%4],{cx:8,cy:12,cz:13});c.simulate()}
 return c;
}
function run(c,A,B,rs){
 const target=mkTarget(B);c.seedField();c.field.set(A);
 const trace=[],picks=[];const init=c.iou(c.field,B);
 for(let cy=0;cy<cycles;cy++){
  const cands=candMode==='fine'?fineCandidates(c,target):c.candidates(target,strength);
  let chosen=[];
  if(strategy==='none')chosen=[];
  else if(strategy==='random'){chosen=[cands[Math.floor(rs()*cands.length)]]}
  else{
   const scored=[];
   for(const cd of cands){
    const act=cd.type!=='none';const dr=act?candDrive(cd):Float32Array.from(c.drive);
    let end;
    if(strategy==='oracle'){const st=c.trueState();st.drive=dr;if(act)st.wave=null;for(let i=0;i<c.cfg.sculptHorizon;i++)c.trueStep(st);end=st.field}
    else{const st=c.modelState();st.drive=dr;if(act)st.wave=null;for(let i=0;i<c.cfg.sculptHorizon;i++)c.modelStep(c.learners.main,st);end=st.field}
    scored.push([rms(c,end,target.field),cd]);
   }
   scored.sort((a,b)=>a[0]-b[0]);
   chosen=scored.slice(0,multi).map(x=>x[1]).filter(x=>x.type!=='none');
   if(!chosen.length&&scored[0][1].type==='none')chosen=[];
  }
  if(chosen.length){
   c.inject(chosen[0].type,{cx:chosen[0].cx,cy:chosen[0].cy,cz:chosen[0].cz,strength:chosen[0].strength,width:chosen[0].width});
   for(const x of chosen.slice(1))c.inject(x.type,{cx:x.cx,cy:x.cy,cz:x.cz,strength:x.strength,width:x.width,additive:true});
  }
  for(let i=0;i<c.cfg.sculptSteps;i++)c.simulate({learn:false,measure:false});
  trace.push(+c.iou(c.field,B).toFixed(3));picks.push(chosen.map(x=>x.type[0]+x.width).join('+')||'-');
 }
 const peak=Math.max(...trace),tail=trace.slice(-4),track=tail.reduce((a,b)=>a+b,0)/tail.length;
 for(let i=0;i<20;i++)c.simulate({learn:false,measure:false});
 return {init:+init.toFixed(3),peak,track:+track.toFixed(3),hold:+c.iou(c.field,B).toFixed(3),trace,picks};
}
const out=arg('out',path.join(here,`morph_${strategy}_${candMode}_${fid}_m${multi}.jsonl`));fs.writeFileSync(out,'');
const c=createCore({seed:7,dreamOracle:false});
if(strategy==='learned')train(c);
for(const pi of pairIdx){
 const [ca,fa,cb,fb]=PAIRS[pi];const A=body(ca,fa),B=body(cb,fb);
 const t0=Date.now();const rs=mulberry32(1234+pi);
 const r=run(c,A,B,rs);
 const VA=ptsOf(A).length,VB=ptsOf(B).length;
 const row={pair:`${ca}#${fa}->${cb}#${fb}`,fid,strategy,cands:candMode,multi,cycles,VA,VB,...r,sec:+((Date.now()-t0)/1000).toFixed(1)};
 fs.appendFileSync(out,JSON.stringify(row)+'\n');
 console.log(row.pair.padEnd(40),'IoU(A,B)',row.init,'peak',row.peak,'track',row.track,'hold',row.hold,row.sec+'s');
}
