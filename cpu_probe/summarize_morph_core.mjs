import fs from 'fs';import path from 'path';import {fileURLToPath} from 'url';
const here=path.dirname(fileURLToPath(import.meta.url));
const mean=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
for(const fid of ['thin','chunky']){
 console.log(`=== ${fid}: mean over 7 pose pairs, IoU with target B`);
 for(const [s,b] of [['none',1],['random',0],['random',1],['learned',0],['learned',1],['oracle',1]]){
  const r=JSON.parse(fs.readFileSync(path.join(here,`morph_core_${s}_${fid}_b${b}.json`),'utf8'));
  console.log(`${s.padEnd(8)} edit menu ${b?'on ':'off'}  start ${mean(r,'init').toFixed(3)}  peak ${mean(r,'peak').toFixed(3)}  track ${mean(r,'track').toFixed(3)}  hold20 ${mean(r,'hold').toFixed(3)}  pairs hold>=.8: ${r.filter(x=>x.hold>=.8).length}/7  mean edits ${mean(r,'edits').toFixed(0)}`);
 }
 console.log('--- learned + edit menu, per pair');
 for(const x of JSON.parse(fs.readFileSync(path.join(here,`morph_core_learned_${fid}_b1.json`),'utf8')))
  console.log(`${x.pair.padEnd(44)} ${x.init} -> peak ${x.peak} hold ${x.hold} edits ${x.edits}  ${x.picks.slice(0,8).join(' ')}`);
}
