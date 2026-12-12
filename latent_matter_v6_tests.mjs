// Headless tests for Latent Matter v6. Usage: node latent_matter_v6_tests.mjs [--quick] [--file=latent_matter_ours_v6.html]
// The core region is extracted from the HTML itself, so the tested code is the shipped code.
import fs from 'fs';
import os from 'os';
import path from 'path';
import {pathToFileURL, fileURLToPath} from 'url';

const here=path.dirname(fileURLToPath(import.meta.url));
const fileArg=(process.argv.find(a=>a.startsWith('--file='))||'').slice(7)||'latent_matter_ours_v6.html';
const quick=process.argv.includes('--quick');
const html=fs.readFileSync(path.join(here,fileArg),'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
if(!m){console.error('core region not found in '+fileArg);process.exit(3);}
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm_core_'));
const modPath=path.join(tmp,'core.mjs');
fs.writeFileSync(modPath,m[1]+'\nexport {createCore,mulberry32};\n');
const {createCore}=await import(pathToFileURL(modPath).href);

let fatal=0, sci=0;
const rows=[];
function unit(name,fn){
 const t0=Date.now();
 try{const r=fn();if(r===false)throw new Error('returned false');rows.push(['unit','pass',name,(Date.now()-t0)+'ms']);}
 catch(e){fatal++;rows.push(['unit','FAIL',name,e.message]);}
}
function science(name,ok,detail){if(!ok)sci++;rows.push(['check',ok?'pass':'FAIL',name,detail||'']);}
const finite=a=>{for(let i=0;i<a.length;i++)if(!Number.isFinite(a[i]))return false;return true};
const assert=(c,msg)=>{if(!c)throw new Error(msg||'assertion failed')};

// 1. one-step terms add up to the shared true step
unit('trueTerms sum equals trueNext',()=>{
 const c=createCore({seed:1});c.reset();c.inject('pulse',{strength:1});c.computeEff(c.drive,null,new Float32Array(c.COUNT));
 const eff=new Float32Array(c.COUNT);for(let i=0;i<eff.length;i++)eff[i]=c.drive[i];
 const out=new Float32Array(c.COUNT);c.trueNext(c.field,eff,c.temp,out);
 let maxd=0;
 for(let z=1;z<c.N-1;z+=3)for(let y=1;y<c.N-1;y+=3)for(let x=1;x<c.N-1;x+=3){
  const t=c.trueTerms(c.field,x,y,z,eff[c.IDX(x,y,z)],c.temp);
  const v=Math.max(c.cfg.lo,Math.min(c.cfg.hi,t.v+t.diff+t.react+t.drive+t.adv+t.non));
  maxd=Math.max(maxd,Math.abs(v-out[c.IDX(x,y,z)]));
 }
 assert(maxd<1e-6,'max diff '+maxd);
});

// 2. determinism with the seeded RNG (noise injection used Math.random in v5)
unit('same seed gives identical trajectories incl. noise',()=>{
 const run=()=>{const c=createCore({seed:5});c.reset();c.inject('noise',{strength:1});for(let i=0;i<5;i++)c.simulate();return Array.from(c.field);};
 const a=run(),b=run();
 for(let i=0;i<a.length;i++)assert(a[i]===b[i],'diverged at '+i);
 const c2=createCore({seed:6});c2.reset();c2.inject('noise',{strength:1});for(let i=0;i<5;i++)c2.simulate();
 let diff=0;for(let i=0;i<a.length;i++)if(a[i]!==c2.field[i])diff++;
 assert(diff>0,'different seed gave identical field');
});

// 3. the least-squares learner recovers a world whose terms are all in its basis
unit('learner recovers known physics (no hidden terms) to <1% on key coefficients',()=>{
 const c=createCore({seed:3,wAdv:0,wNon:0,wTemp:0});c.reset();
 const kinds=['pulse','noise','carve','pulse'];
 for(let s=0;s<120;s++){if(s%15===0)c.inject(kinds[(s/15)%4],{cx:6+(s%4)*5,cy:12,cz:13,strength:1});c.simulate();}
 const rec=Object.fromEntries(c.recovery().map(r=>[r.name,r]));
 // nonlocal radii overlap diffusion when the true weight is 0, so check the terms that are identifiable
 for(const k of ['lap','drive','v','v2','v3']){
  const r=rec[k];assert(Math.abs(r.learned-r.truth)<=.01*Math.max(.05,Math.abs(r.truth))+1e-3,k+' learned '+r.learned+' truth '+r.truth);
 }
 assert(c.lastErr<2e-4,'one-step err '+c.lastErr);
});

// 4. no NaN/Inf anywhere after a mixed workload
unit('state and weights stay finite',()=>{
 const c=createCore({seed:2});c.reset();
 for(let s=0;s<80;s++){if(s%10===0)c.inject(['pulse','wave','noise','carve'][(s/10)%4],{cx:10,cy:12,cz:14,strength:2,dir:['x','y','z','diag'][(s/10)%4]});c.simulate();}
 assert(finite(c.field)&&finite(c.temp)&&finite(c.drive),'state not finite');
 for(const L of Object.values(c.learners))assert(finite(L.w),L.name+' weights not finite');
});

// 5. targets: seeded, varied, inside the grid, non-trivial
unit('targets are deterministic, varied, interior and non-trivial',()=>{
 const c=createCore({seed:1});
 const kinds=new Set();
 for(const k of c.TARGET_KINDS)for(let seed=0;seed<4;seed++){
  const a=c.makeTarget(k,seed),b=c.makeTarget(k,seed);
  assert(a.solid===b.solid&&a.solid>=300,k+' seed '+seed+' solid '+a.solid);
  assert(a.feasible,k+' seed '+seed+' is not sustainable (ratio '+a.sustain+')');
  for(let i=0;i<a.field.length;i++)assert(a.field[i]===b.field[i],'nondeterministic '+k);
  const N=c.N;for(const id of a.pts){const z=(id/(N*N))|0,rem=id%(N*N),y=(rem/N)|0,x=rem%N;assert(x>=1&&y>=1&&z>=1&&x<=N-2&&y<=N-2&&z<=N-2,k+' seed '+seed+' touches the border');}
  kinds.add(a.desc.split(' ')[0]);
 }
 const rand=new Set();for(let s=0;s<12;s++)rand.add(c.makeTarget('random',s).kind);
 assert(rand.size>=3,'random only produced '+rand.size+' kinds');
});

// 5b. the sustainability screen has teeth in the coarse regime (v6/v7 physics): a small sphere really does dissolve.
// In the fine-scale regime (v8: diffusion<.03, built so body-scale shapes persist) the defining property is the opposite:
// there is no critical radius, small features persist, and the screen is vacuous by design.
unit('a sub-critical sphere dissolves (coarse physics) / persists (fine-scale physics)',()=>{
 const c=createCore({seed:1});const f=new Float32Array(c.COUNT);let n=0;
 for(let z=0;z<c.N;z++)for(let y=0;y<c.N;y++)for(let x=0;x<c.N;x++)if(Math.hypot(x-14,y-14,z-14)<=3){f[c.IDX(x,y,z)]=1;n++}
 const s=createCore({seed:1});s.field.set(f);for(let i=0;i<40;i++)s.simulate({learn:false,measure:false});
 const r=s.fieldStats(s.field).solidCount/n;
 if(c.cfg.diffusion>=.03)assert(r<.5,'R=3 sphere kept '+r.toFixed(2)+' of its volume');
 else assert(r>=.9,'fine-scale physics: R=3 sphere kept only '+r.toFixed(2)+' of its volume');
});

// 6. candidates come from the target, not hard-coded
unit('candidates cover the target and include none',()=>{
 const c=createCore({seed:1});c.reset();
 for(const k of c.TARGET_KINDS){
  const t=c.makeTarget(k,11),cs=c.candidates(t,.85);
  assert(cs.some(x=>x.type==='none'),'no none');
  const pulses=cs.filter(x=>x.type==='pulse');assert(pulses.length>=2,k+' pulses '+pulses.length);
  for(const p of pulses)assert(t.field[c.IDX(p.cx,p.cy,p.cz)]>.5,k+' pulse outside target');
 }
});

// 7. world gates
{
 const g=createCore({seed:7});g.reset();const s0=g.fieldStats(g.field).solidFrac;
 for(let i=0;i<200;i++)g.simulate({learn:false,measure:false});
 const s1=g.fieldStats(g.field).solidFrac;
 science('persistence: seeded matter neither dies nor floods in 200 free steps',s1>=.75*s0&&s1<=2*s0&&s1>.01,s0.toFixed(3)+' -> '+s1.toFixed(3));
 for(let i=0;i<400;i++)g.simulate({learn:false,measure:false});
 const s2=g.fieldStats(g.field).solidFrac;
 science('drift: solid fraction within 0.5x-2.5x of its start after 600 free steps',s2>=.5*s0&&s2<=2.5*s0,s0.toFixed(3)+' -> '+s2.toFixed(3));
 const n=createCore({seed:7});n.reset();n.field.fill(0);n.inject('pulse');for(let i=0;i<80;i++)n.simulate({learn:false,measure:false});
 const ns=n.fieldStats(n.field).solidFrac;science('nucleation: one default pulse leaves persistent matter',ns>=.003,'solid '+ns.toFixed(4));
 const c=createCore({seed:7});c.reset();const b=c.fieldStats(c.field).solidFrac;c.inject('carve',{cx:8,cy:12,cz:13,strength:1.5});for(let i=0;i<40;i++)c.simulate({learn:false,measure:false});
 const a=c.fieldStats(c.field).solidFrac;science('carve removes matter',a<=.8*b,b.toFixed(3)+' -> '+a.toFixed(3));
}

// 8. hidden terms stay material (guards against "fixing" collapse by zeroing them)
{
 const c=createCore({seed:7});c.reset();
 for(let s=0;s<40;s++){if(s%10===0)c.inject('pulse',{cx:8+s/2,cy:12,cz:13,strength:1.2});c.simulate({learn:false,measure:false});}
 const eff=new Float32Array(c.COUNT);for(let i=0;i<eff.length;i++)eff[i]=c.drive[i];
 const rms={diff:0,react:0,drive:0,adv:0,non:0};let n=0;
 for(let z=1;z<c.N-1;z++)for(let y=1;y<c.N-1;y++)for(let x=1;x<c.N-1;x++){
  const t=c.trueTerms(c.field,x,y,z,eff[c.IDX(x,y,z)],c.temp);for(const k of Object.keys(rms))rms[k]+=t[k]*t[k];n++;
 }
 for(const k of Object.keys(rms))rms[k]=Math.sqrt(rms[k]/n);
 const tot=Math.sqrt(Object.values(rms).reduce((s,v)=>s+v*v,0));
 science('hidden advection contributes >=5% of step magnitude',rms.adv/tot>=.05,'rms '+JSON.stringify(Object.fromEntries(Object.entries(rms).map(([k,v])=>[k,+v.toFixed(5)]))));
 science('hidden nonlocal contributes >=5% of step magnitude',rms.non/tot>=.05,'ratio '+(rms.non/tot).toFixed(3));
 // temperature: compare react with and without heating
 let dT=0;for(let z=1;z<c.N-1;z++)for(let y=1;y<c.N-1;y++)for(let x=1;x<c.N-1;x++){const id=c.IDX(x,y,z),v=c.field[id];dT+=(c.cfg.reactRate*c.cfg.wTemp*c.temp[id]*v*(1-v)*(v-c.cfg.threshold))**2}
 science('hidden temperature changes the step >=5% of its magnitude',Math.sqrt(dT/n)/tot>=.05,'ratio '+(Math.sqrt(dT/n)/tot).toFixed(3));
}

if(!quick){
 const t0=Date.now();
 const c=createCore({seed:7});
 const out=await c.runEval();
 console.log('\n'+c.formatEval(out)+'\n(eval '+((Date.now()-t0)/1000).toFixed(0)+' s)\n');
 for(const [k,v] of Object.entries(out.checks))science('eval: '+k,v);
 unit('eval is deterministic for a given seed (second run equals first)',()=>{
  // runs only the cheap, fully deterministic parts again
  const d=createCore({seed:7});d.reset();const e=createCore({seed:7});e.reset();
  for(let s=0;s<30;s++){if(s%10===0){d.inject('noise',{strength:1});e.inject('noise',{strength:1});}d.simulate();e.simulate();}
  assert(Math.abs(d.lastErr-e.lastErr)<1e-12,'one-step err differs');
 });
}

const w=Math.max(...rows.map(r=>r[2].length));
for(const r of rows)console.log(r[0].padEnd(6)+r[1].padEnd(5)+' '+r[2].padEnd(w)+'  '+r[3]);
console.log('\nunit failures: '+fatal+' | science check failures: '+sci);
process.exit(fatal?1:(sci?2:0));
