import fs from 'fs';import path from 'path';import {fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url)), out='C:/Users/emman/Downloads/latent matter/poses';fs.mkdirSync(out,{recursive:true});
const meta=JSON.parse(fs.readFileSync(path.join(here,'bodies/bodies.json'),'utf8'));
const buf=fs.readFileSync(path.join(here,'bodies/bodies.f32'));const all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4),COUNT=meta.N**3;
const want=[['walk',0],['walk',16],['walk',32],['sit_on_chair',0],['sit_on_chair',16],['jump_over_obstacle',0],['jump_over_obstacle',16],['idle',0]],cfgs={'8cm_min1':'thin','8cm_min1.5':'chunky'};
let n=0;for(const [clip,frame] of want)for(const [cfg,tag] of Object.entries(cfgs)){
 const i=meta.bodies.findIndex(b=>b.clip===clip&&b.frame===frame&&b.config===cfg);if(i<0)throw new Error('missing '+clip+frame+cfg);
 const f=Float32Array.from(all.subarray(i*COUNT,(i+1)*COUNT));fs.writeFileSync(path.join(out,`${clip}_${frame}_${tag}.f32`),Buffer.from(f.buffer));n++;
}
console.log('wrote',n,'pose files, each',COUNT*4,'bytes');
