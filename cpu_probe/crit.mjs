import fs from 'fs';import os from 'os';import path from 'path';import {pathToFileURL} from 'url';
const html=fs.readFileSync('C:/Users/emman/Downloads/latent matter/latent_matter_ours_v8.html','utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_cr_'));fs.writeFileSync(path.join(tmp,'core.mjs'),m[1]+'\nexport {createCore};\n');
const {createCore}=await import(pathToFileURL(path.join(tmp,'core.mjs')).href);
for(const R of [0.8,1,1.2,1.5,2,2.5,3]){
 const c=createCore({seed:1});const f=new Float32Array(c.COUNT);let n=0;
 for(let z=0;z<c.N;z++)for(let y=0;y<c.N;y++)for(let x=0;x<c.N;x++)if(Math.hypot(x-14,y-14,z-14)<=R){f[c.IDX(x,y,z)]=1;n++}
 const s=createCore({seed:1});s.field.set(f);for(let i=0;i<40;i++)s.simulate({learn:false,measure:false});
 console.log('R',R,'voxels',n,'kept',(s.fieldStats(s.field).solidCount/n).toFixed(2));
}
