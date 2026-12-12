// Dump a body pose free-running under the baseline world and under wNon=0 (best case in the sweep), for rendering.
import fs from 'fs';
import os from 'os';
import path from 'path';
import {pathToFileURL, fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const html=fs.readFileSync('C:/Users/emman/Downloads/latent matter/latent_matter_ours_v7.html','utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_sn_'));
fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));const all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const COUNT=28**3;
const i=meta.bodies.findIndex(b=>b.clip==='walk'&&b.frame===16&&b.config==='8cm_min1.5');
const f0=Float32Array.from(all.subarray(i*COUNT,(i+1)*COUNT));
const out={N:28,runs:{}};
for(const [label,cfg] of [['baseline',{}],['wNon0',{wNon:0}],['wNon0_D.03',{wNon:0,diffusion:.03}]]){
 const c=createCore(Object.assign({seed:7,dreamOracle:false},cfg));c.field.set(f0);
 const snaps={};snaps[0]=Array.from(f0,v=>v>.5?1:0);
 for(let s=1;s<=150;s++){c.simulate({learn:false,measure:false});if([10,40,80,150].includes(s))snaps[s]=Array.from(c.field,v=>v>.5?1:0)}
 out.runs[label]=snaps;
}
fs.writeFileSync(path.join(here,'physics_snap.json'),JSON.stringify(out));
console.log('ok');
