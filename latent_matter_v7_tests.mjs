// Headless tests for the Latent Matter v7 shape explorer.
// Usage: node latent_matter_v7_tests.mjs [--eval] [--seeds=7,8] [--cycles=16] [--file=latent_matter_ours_v7.html]
// The v6 physics/learner/sculpt tests still apply to v7: node latent_matter_v6_tests.mjs --quick --file=latent_matter_ours_v7.html
// The core region is extracted from the HTML itself, so the tested code is the shipped code.
import fs from 'fs';
import os from 'os';
import path from 'path';
import {pathToFileURL, fileURLToPath} from 'url';

const here=path.dirname(fileURLToPath(import.meta.url));
const arg=(k,d)=>{const a=process.argv.find(x=>x.startsWith('--'+k+'='));return a?a.slice(k.length+3):d};
const file=arg('file','latent_matter_ours_v7.html');
const html=fs.readFileSync(path.join(here,file),'utf8');
const m=html.match(/\/\/#region core([\s\S]*?)\/\/#endregion core/);
if(!m){console.error('core region not found in '+file);process.exit(3);}
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'lm7_core_'));
const modPath=path.join(tmp,'core.mjs');
const exportNames=['createCore','mulberry32','createNavigator','createSidecarClient','arenaRun'].filter(n=>new RegExp('function '+n+'\\b').test(m[1]));
fs.writeFileSync(modPath,m[1]+'\nexport {'+exportNames.join(',')+'};\n');
const coreMod=await import(pathToFileURL(modPath).href);
const {createCore,createNavigator,createSidecarClient,arenaRun}=coreMod;

let fatal=0, sci=0;
const rows=[];
const only=arg('only','');
async function unit(name,fn){
 if(only&&!name.includes(only))return; // --only=<substring> runs just the matching units
 const t0=Date.now();
 try{const r=await fn();if(r===false)throw new Error('returned false');rows.push(['unit','pass',name,(Date.now()-t0)+'ms']);}
 catch(e){fatal++;rows.push(['unit','FAIL',name,e.message]);}
}
function science(name,ok,detail){if(!ok)sci++;rows.push(['check',ok?'pass':'FAIL',name,detail||'']);}
const assert=(c,msg)=>{if(!c)throw new Error(msg||'assertion failed')};
const near=(a,b,e)=>Math.abs(a-b)<=e;

// ---- helpers: analytic shapes written straight into a field ----
function paint(c,inside){const f=new Float32Array(c.COUNT);for(let z=0;z<c.N;z++)for(let y=0;y<c.N;y++)for(let x=0;x<c.N;x++)if(inside(x,y,z))f[c.IDX(x,y,z)]=1;return f}
const sphere=(cx,cy,cz,R)=>(x,y,z)=>Math.hypot(x-cx,y-cy,z-cz)<=R;
const topo=s=>[s.b0,s.b1,s.b2].join(',');

// 1. topology of known shapes
await unit('signature: sphere 1,0,0 | torus 1,1,0 | two blobs 2,0,0 | hollow sphere 1,0,1 | empty 0,0,0',()=>{
 const c=createCore({seed:1});
 assert(topo(c.signature(paint(c,sphere(14,14,14,7))))==='1,0,0','sphere');
 const R=6.5,r=3.5;
 assert(topo(c.signature(paint(c,(x,y,z)=>(Math.hypot(x-14,y-14)-R)**2+(z-14)**2<=r*r)))==='1,1,0','torus');
 assert(topo(c.signature(paint(c,(x,y,z)=>sphere(8,14,14,5)(x,y,z)||sphere(20,14,14,5)(x,y,z))))==='2,0,0','two blobs');
 assert(topo(c.signature(paint(c,(x,y,z)=>{const r=Math.hypot(x-14,y-14,z-14);return r<=9&&r>=5.5})))==='1,0,1','hollow');
 assert(topo(c.signature(new Float32Array(c.COUNT)))==='0,0,0','empty');
 // genus 2: two tunnels through a slab
 const slab=paint(c,(x,y,z)=>Math.abs(x-14)<=9&&Math.abs(y-14)<=6&&Math.abs(z-14)<=3&&!(Math.hypot(x-9,y-14)<=2.2)&&!(Math.hypot(x-19,y-14)<=2.2));
 assert(topo(c.signature(slab))==='1,2,0','double-tunnel slab got '+topo(c.signature(slab)));
});

// 2. invariance: translated and rotated copies are the same shape; real different shapes are not
await unit('signature is translation/rotation invariant and separates different topologies',()=>{
 const c=createCore({seed:1});
 const a=c.signature(paint(c,(x,y,z)=>((x-12)/8)**2+((y-14)/5)**2+((z-14)/5)**2<=1));
 const shifted=c.signature(paint(c,(x,y,z)=>((x-15)/8)**2+((y-12)/5)**2+((z-13)/5)**2<=1));
 const rotated=c.signature(paint(c,(x,y,z)=>((x-14)/5)**2+((y-12)/8)**2+((z-14)/5)**2<=1));
 assert(c.sigDist(a,shifted)<.08,'translated dist '+c.sigDist(a,shifted));
 assert(c.sigDist(a,rotated)<.08,'rotated dist '+c.sigDist(a,rotated));
 const torus=c.signature(paint(c,(x,y,z)=>(Math.hypot(x-14,y-14)-6.5)**2+(z-14)**2<=12.25));
 const two=c.signature(paint(c,(x,y,z)=>sphere(8,14,14,5)(x,y,z)||sphere(20,14,14,5)(x,y,z)));
 assert(c.sigDist(a,torus)>c.cfg.nodeRadius&&c.sigDist(a,two)>c.cfg.nodeRadius&&c.sigDist(torus,two)>c.cfg.nodeRadius,'topology classes not separated');
 assert(c.sigDist(a,a)===0&&near(c.sigDist(a,torus),c.sigDist(torus,a),1e-12),'metric not symmetric');
});

// 3. specks and tiny cavities are ignored
await unit('signature ignores specks and tiny enclosed cavities',()=>{
 const c=createCore({seed:1});
 const base=paint(c,sphere(14,14,14,7)), s0=c.signature(base);
 const sp=Float32Array.from(base);for(const [x,y,z] of [[2,2,2],[2,3,2],[3,2,2],[3,3,2],[2,2,3]])sp[c.IDX(x,y,z)]=1;
 const cv=Float32Array.from(base);for(const [x,y,z] of [[14,14,14],[15,14,14]])cv[c.IDX(x,y,z)]=0;
 assert(topo(c.signature(sp))==='1,0,0'&&topo(c.signature(cv))==='1,0,0','specks/cavities counted');
 assert(c.sigDist(s0,c.signature(sp))<.02,'speck moved the signature');
});

// 4. Dijkstra over a hand-built graph
await unit('findPath prefers cheap, reliable edges; null when unreachable; ignores self-loops',()=>{
 const c=createCore({seed:1});
 for(let i=0;i<5;i++)c.graph.nodes.push({id:i,sig:{V:0,b0:0,b1:0,b2:0,a2:0,a3:0,c:0},proto:new Float32Array(c.COUNT),visits:1,stable:0});
 const act=(f,t,steps,hit,tried)=>{const e=c.recordEdge(f,t,'act',{prims:[{type:'pulse',cx:f+3,cy:5,cz:t+3,width:40,strength:1}]},steps);e.actions[0].hit=hit;e.actions[0].tried=tried;return e};
 act(0,1,14,1,1);act(1,3,14,1,1);          // cost 14+14 = 28 via node 1
 act(0,2,14,1,10);act(2,3,14,1,1);         // unreliable first hop: much more expensive
 c.recordEdge(3,3,'wait',null,20);          // self-loop must be ignored
 const p=c.findPath(0,3);assert(p&&p.map(e=>e.from+'>'+e.to).join(' ')==='0>1 1>3','path '+(p&&p.map(e=>e.from+'>'+e.to)));
 assert(c.findPath(0,4)===null,'unreachable node got a path');
 assert(c.findPath(2,2).length===0,'self path not empty');
 act(1,4,14,1,1);assert(c.findPath(0,4).map(e=>e.to).join(',')==='1,4','extended path');
});

// 5. imagination with the true dynamics matches the true world exactly (so the oracle ablation is a true upper bound)
await unit('oracle imagination of an action equals what the world then does',()=>{
 const c=createCore({seed:3});c.reset();
 for(let k=0;k<4;k++){
  const a=c.randomAction(createCoreRng(k+10)), img=c.imagine(a,'oracle',c.cfg.settleSteps);
  const snap=c.snapshot();c.applyAction(a);for(let i=0;i<c.cfg.settleSteps;i++)c.simulate({learn:false,measure:false});
  let md=0;for(let i=0;i<c.COUNT;i++)md=Math.max(md,Math.abs(img[i]-c.field[i]));
  assert(md<1e-5,'action '+k+' max diff '+md);
  c.restore(snap);
 }
});
function createCoreRng(seed){let a=seed|0;return()=>{a=(a+0x6D2B79F5)|0;let t=Math.imul(a^a>>>15,1|a);t=(t+Math.imul(t^t>>>7,61|t))^t;return((t^t>>>14)>>>0)/4294967296}}

// 6. snapshot/restore is exact
await unit('snapshot/restore reproduces the exact trajectory',()=>{
 const c=createCore({seed:2});c.reset();c.inject('pulse',{strength:1.2});for(let i=0;i<6;i++)c.simulate({learn:false,measure:false});
 const s=c.snapshot();for(let i=0;i<10;i++)c.simulate({learn:false,measure:false});const a=Float32Array.from(c.field);
 c.restore(s);for(let i=0;i<10;i++)c.simulate({learn:false,measure:false});
 for(let i=0;i<a.length;i++)assert(a[i]===c.field[i],'diverged at '+i);
});

// 7. cycle bookkeeping + determinism
let sharedCore=null;
await unit('exploreCycle records act+wait edges, flags landmarks from free-run self-loops, is deterministic',async()=>{
 const run=async()=>{const c=createCore({seed:7});c.reset();const rec=await c.exploreRun('random',4);return {c,rec}};
 const A=await run(), B=await run(); sharedCore=A.c;
 const edgeTotal=[...A.c.graph.edges.values()].reduce((s,e)=>s+e.count,0);
 assert(edgeTotal===8,'edge observations '+edgeTotal+' (expected 2 per cycle)');
 for(const r of A.rec){assert(r.stable===(r.postId===r.probeId),'stable flag');}
 for(const n of A.c.graph.nodes)assert((n.stable>0)===[...A.c.graph.edges.values()].some(e=>e.kind==='wait'&&e.from===n.id&&e.to===n.id),'landmark '+n.id+' not backed by a self-loop');
 assert(JSON.stringify(A.rec.map(r=>[r.preId,r.postId,r.probeId,+r.drift.toFixed(9)]))===JSON.stringify(B.rec.map(r=>[r.preId,r.postId,r.probeId,+r.drift.toFixed(9)])),'cycles not deterministic');
 assert(A.c.graph.nodes.length===B.c.graph.nodes.length,'node counts differ');
});

// 8. human action goes through the same recorded cycle
await unit('a human action is recorded like any other (edge + prediction scored)',async()=>{
 const c=createCore({seed:7});c.reset();
 const r=await c.exploreCycle('human',{action:{prims:[{type:'pulse',cx:14,cy:14,cz:14,width:40,strength:1}]}});
 assert(r.policy==='human'&&r.cycle===1&&c.graph.edges.size>=2,'not recorded');
 assert(Number.isFinite(r.predErr),'prediction not scored');
});

// 9. model-guided choice: random during warm-up, scored candidates afterwards
await unit('model policy is random during warm-up, then scores imagined outcomes (novelty/uncertainty/control)',async()=>{
 const c=createCore({seed:7,warmup:2,exploreK:6});c.reset();
 const w=c.chooseAction('model');assert(w.scores===null,'warm-up should not score');
 await c.exploreRun('model',2);
 const g=c.chooseAction('model');
 assert(g.scores&&['score','nov','unc','ctl'].every(k=>Number.isFinite(g.scores[k])),'no scores after warm-up');
 assert(g.predSig&&Number.isFinite(g.predSig.V),'no predicted signature');
});

// 10. replaying a stable observed transition from the same state reaches the same node (the map is usable)
await unit('graph navigation replays an observed action and reaches its stable node from the same start',async()=>{
 const c=createCore({seed:7});c.reset();const start=c.snapshot();
 const recs=await c.exploreRun('random',3);
 const first=recs[0];
 c.restore(start);
 const goal=c.graph.nodes[first.postId];
 const r=await c.navigate(first.postId,'graph',{record:false});
 assert(r.replayHits>=1||first.preId===first.postId,'replay did not hit the recorded node');
 if(goal.stable>0)assert(r.success,'stable goal not reached after replay (dist '+r.dist+')');
});

// 11. a multi-leg path is replayed closed-loop from the same start and every leg reproduces its recorded outcome
await unit('graph navigation replays a 2-leg path (each leg reproduces its recorded outcome)',async()=>{
 const c=createCore({seed:7});c.reset();
 const recs=await c.exploreRun('random',3);
 assert(recs[0].preId!==recs[0].postId&&recs[1].preId!==recs[1].postId,'test needs two real transitions');
 c.seedField();
 const r=await c.navigate(recs[1].postId,'graph',{record:false});
 assert(r.replayMisses===0&&r.replayHits>=2,'legs '+r.legs+' hits '+r.replayHits+' misses '+r.replayMisses);
});

// 12. replay is judged by the recorded outcome, not by the node centre (which drifts when a node is re-centred on stable visits)
await unit('replay counts as a hit when the recorded outcome is reproduced even if the node centre has drifted',async()=>{
 const c=createCore({seed:7});c.reset();
 const recs=await c.exploreRun('random',2);
 const n=c.graph.nodes[recs[0].postId];
 assert(n.id!==recs[0].preId,'test needs a real transition');
 const edge=[...c.graph.edges.values()].find(e=>e.kind==='act'&&e.to===n.id);
 assert(edge&&edge.actions[0].post,'edge did not store the signature its action produced');
 n.sig={...n.sig,V:Math.round(n.sig.V*2.2),a2:n.sig.a2*.6}; // centre drifted far from the first observation
 assert(c.sigDist(n.sig,edge.actions[0].post)>c.cfg.nodeRadius,'drift setup failed');
 c.seedField();
 const r=await c.navigate(n.id,'graph',{record:false,maxLegs:1});
 assert(r.replayHits===1&&r.replayMisses===0,'hits '+r.replayHits+' misses '+r.replayMisses);
});

// 13. the map is derived from the log: rebuilding with the same parameters reproduces it exactly (nodes, members, edges, replay statistics)
const mapSummary=c=>JSON.stringify({
 nodes:c.graph.nodes.map(n=>[n.id,n.visits,n.stable,n.sig.V,+n.sig.a2.toFixed(9),+n.sig.c.toFixed(9),n.members.join(','),n.born,n.by,n.protoObs]),
 edges:[...c.graph.edges.entries()].sort((a,b)=>a[0]<b[0]?-1:1).map(([k,e])=>[k,e.count,e.steps,e.actions.map(a=>[a.key,a.tried,a.hit,a.post&&a.post.V])]),
 obs:c.log.obs.length,logEdges:c.log.edges.length,stableLog:c.log.stable.length,revisit:c.log.revisit.length});
await unit('rebuildFromLog reproduces the exact map (nodes, members, edges, replay statistics), including navigation misses',async()=>{
 const c=createCore({seed:7});c.reset();
 await c.exploreRun('random',5);
 c.seedField();await c.navigate(c.graph.nodes.length-1,'graph',{record:true}); // adds replay statistics and possibly miss edges
 const before=mapSummary(c);
 const info=c.rebuildFromLog();
 assert(info.nodes===c.graph.nodes.length,'rebuild result inconsistent');
 const after=mapSummary(c);
 assert(before===after,'rebuilt map differs\n'+before.slice(0,400)+'\n'+after.slice(0,400));
 assert(c.log.nodeOf.length===c.log.obs.length&&c.log.nodeOf.every(i=>i>=0&&i<c.graph.nodes.length),'observation->node index broken');
});

// 14. drift guard on real exploration (seed 8 used to build a hub whose centre moved .58 > nodeRadius from its first observation)
await unit('no node drifts from its anchor beyond anchorFactor*nodeRadius; members stay inside the node',async()=>{
 const c=createCore({seed:8,dreamOracle:false});c.reset();
 await c.exploreRun('model',14);
 const lim=c.cfg.anchorFactor*c.cfg.nodeRadius+1e-9;let worst=0,hub=0;
 for(const n of c.graph.nodes){
  worst=Math.max(worst,c.sigDist(n.sig,n.anchor));hub=Math.max(hub,n.visits);
  for(const i of n.members)assert(c.sigDist(c.log.obs[i].sig,n.anchor)<=lim,'member '+i+' of node '+n.id+' is '+c.sigDist(c.log.obs[i].sig,n.anchor).toFixed(3)+' from the anchor');
  assert(n.members.length<=c.cfg.memberCap,'member cap');
  assert(n.proto&&n.proto.length===c.COUNT,'node '+n.id+' has no prototype');
 }
 assert(worst<=lim,'centre drift '+worst.toFixed(3));
 console.log('   [drift test] nodes '+c.graph.nodes.length+' hub visits '+hub+' worst centre-anchor '+worst.toFixed(3)+' (limit '+lim.toFixed(3)+')');
});

// 15. exploring must actually train the learner (a name clash once silently turned learning off in the core)
await unit('exploreCycle trains the learner (updates grow, prediction error is recorded) and learn:false does not',async()=>{
 const c=createCore({seed:7});c.reset();
 assert(c.learners.main.updates===0,'learner not cold at start');
 await c.exploreCycle('random');
 const u=c.learners.main.updates;
 assert(u>=c.cfg.settleSteps+c.cfg.probeSteps,'learner updates after one cycle: '+u);
 await c.exploreCycle('random',{learn:false});
 assert(c.learners.main.updates===u,'learn:false still updated the learner');
});

// 16. W3: the invariant descriptor is well-formed, invariant to pose, and separates different shapes
const l2=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=(a[i]-b[i])**2;return Math.sqrt(s)};
await unit('descriptor: normalised histograms, pose invariance, separates sphere/torus/two blobs/hollow',()=>{
 const c=createCore({seed:1});
 const ell=(cx,cy,cz,a,b,cc)=>(x,y,z)=>((x-cx)/a)**2+((y-cy)/b)**2+((z-cz)/cc)**2<=1;
 const A=c.signature(paint(c,ell(12,14,14,8,5,5))), T=c.signature(paint(c,ell(15,12,13,8,5,5))), Rt=c.signature(paint(c,ell(14,12,14,5,8,5)));
 assert(A.desc.length===c.DESC_N,'descriptor length');
 let sh=0,dp=0;for(let i=0;i<10;i++)sh+=A.desc[i];for(let i=10;i<15;i++)dp+=A.desc[i];
 assert(near(sh,1,1e-4)&&near(dp,1,1e-4),'histograms not normalised '+sh+' '+dp);
 for(const v of A.desc)assert(Number.isFinite(v),'non-finite descriptor entry');
 const torus=c.signature(paint(c,(x,y,z)=>(Math.hypot(x-14,y-14)-6.5)**2+(z-14)**2<=12.25));
 const two=c.signature(paint(c,(x,y,z)=>sphere(8,14,14,5)(x,y,z)||sphere(20,14,14,5)(x,y,z)));
 const hollow=c.signature(paint(c,(x,y,z)=>{const r=Math.hypot(x-14,y-14,z-14);return r<=9&&r>=5.5}));
 const ball=c.signature(paint(c,sphere(14,14,14,7)));
 // arbitrary (non-lattice) rotation: ellipsoid tilted 35 degrees about z and 20 about x, which exercises voxelisation noise
 const tilt=(x,y,z)=>{const X=x-14,Y=y-14,Z=z-14,a=.61,b=.35,x1=Math.cos(a)*X+Math.sin(a)*Y,y1=-Math.sin(a)*X+Math.cos(a)*Y,y2=Math.cos(b)*y1+Math.sin(b)*Z,z2=-Math.sin(b)*y1+Math.cos(b)*Z;return (x1/8)**2+(y2/5)**2+(z2/5)**2<=1};
 const Tl=c.signature(paint(c,tilt)), dTilt=l2(A.desc,Tl.desc);
 assert(dTilt<.35,'tilted copy descriptor distance '+dTilt);
 console.log('   [descriptor] tilted (non-lattice rotation) '+dTilt.toFixed(3)+', hand sigDist '+c.sigDistHand(A,Tl).toFixed(3));
 const dT=l2(A.desc,T.desc), dR=l2(A.desc,Rt.desc);
 const others=[ball,torus,two,hollow].map(s=>l2(A.desc,s.desc));
 console.log('   [descriptor] translated '+dT.toFixed(3)+' rotated '+dR.toFixed(3)+' vs ball/torus/two/hollow '+others.map(x=>x.toFixed(2)).join('/'));
 assert(dT<.35&&dR<.35,'pose changes the descriptor too much: '+dT+' '+dR);
 assert(Math.min(...others)>3*Math.max(dT,dR),'other shapes not separated from pose-changed copies');
 assert(hollow.desc[25]>.1&&A.desc[25]===0,'cavity volume fraction');
 assert(c.signature(new Float32Array(c.COUNT)).desc.every(v=>v===0),'empty descriptor');
});

// 17. Jacobi eigensolver
await unit('jacobiEig: A V = V diag(l), V orthonormal, trace preserved',()=>{
 const c=createCore({seed:1}), n=9, r=(function(){let s=12345;return()=>((s=(s*1103515245+12345)%2147483648)/2147483648-.5)})();
 const A=new Float64Array(n*n);for(let i=0;i<n;i++)for(let j=i;j<n;j++){const v=r();A[i*n+j]=v;A[j*n+i]=v}
 const A0=Float64Array.from(A), e=c.jacobiEig(Float64Array.from(A),n);
 let tr=0,sv=0;for(let i=0;i<n;i++){tr+=A0[i*n+i];sv+=e.vals[i]}
 assert(near(tr,sv,1e-9),'trace');
 for(let j=0;j<n;j++){
  for(let i=0;i<n;i++){let av=0;for(let k=0;k<n;k++)av+=A0[i*n+k]*e.vecs[k*n+j];assert(near(av,e.vals[j]*e.vecs[i*n+j],1e-8),'A v != l v')}
  for(let k=0;k<n;k++){let d=0;for(let i=0;i<n;i++)d+=e.vecs[i*n+j]*e.vecs[i*n+k];assert(near(d,j===k?1:0,1e-9),'not orthonormal')}
 }
});

// 18. SFA recovers a planted slow signal hidden among fast noise, rotated into mixed coordinates
await unit('slowFeatures recovers a planted slow signal (|corr|>.95), unit variance, ascending slowness',()=>{
 const c=createCore({seed:1});
 let s=777;const rnd=()=>((s=(s*1103515245+12345)%2147483648)/2147483648-.5)*3.4641; // ~unit variance
 const T=600, slow=[], X=[], pairs=[];
 const th=.9, cs=Math.cos(th), sn=Math.sin(th);
 for(let t=0;t<T;t++){
  const sl=Math.sin(t*.04)*1.4142, f1=rnd(), f2=rnd();slow.push(sl);
  X.push(Float64Array.from([cs*sl-sn*f1,sn*sl+cs*f1,.6*f2+.4*sl,f2]));
  if(t>0)pairs.push([t-1,t]);
 }
 const sf=c.slowFeatures(X,pairs,2,1e-3);
 assert(sf.rank===3,'the data has 3 independent directions (4 columns, one dependency); rank '+sf.rank);
 const z=X.map(x=>{let v=0;for(let i=0;i<4;i++)v+=sf.W[i]*(x[i]-sf.mu[i]);return v});
 const mz=z.reduce((p,q)=>p+q,0)/T, ms=slow.reduce((p,q)=>p+q,0)/T;
 let cov=0,vz=0,vs=0;for(let t=0;t<T;t++){cov+=(z[t]-mz)*(slow[t]-ms);vz+=(z[t]-mz)**2;vs+=(slow[t]-ms)**2}
 const corr=Math.abs(cov/Math.sqrt(vz*vs));
 assert(corr>.95,'corr '+corr.toFixed(3));
 assert(near(vz/T,1,.1),'variance '+(vz/T));
 assert(sf.slowness[0]<=sf.slowness[1],'slowness not ascending');
});

// 19. W3 on real exploration data: the fit is deterministic, the gate and activation agree, rebuild is consistent
await unit('fitEmbedding on real exploration frames: too-little-data guard, determinism, gate==activation, consistent rebuilt map, reset deactivates',async()=>{
 const c=createCore({seed:7,dreamOracle:false});c.reset();
 assert(c.fitEmbedding().ok===false,'fit with no data should be refused');
 await c.exploreRun('random',14);
 assert(c.log.frames.length===5*14,'frames '+c.log.frames.length);
 assert(c.log.frames.every(f=>f.sig.desc&&f.sig.desc.length===c.DESC_N),'frame without descriptor');
 const nodes0=c.graph.nodes.length, hand0=mapSummary(c);
 const r1=c.fitEmbedding();
 assert(r1.ok,'fit refused: '+r1.reason);
 assert(Number.isFinite(r1.aucLearned)&&Number.isFinite(r1.aucHand),'AUC not finite');
 assert(r1.active===r1.passed&&c.emb.active===r1.passed,'activation does not follow the gate');
 console.log('   [embedding] seed 7, 14 random cycles, '+r1.frames+' frames, '+r1.heldOutPairs+' held-out pairs: AUC learned '+r1.aucLearned.toFixed(3)+' vs hand '+r1.aucHand.toFixed(3)+' -> '+(r1.passed?'ACTIVE':'hand metric kept')+'; scale '+r1.scale.toFixed(2)+'; slowness '+r1.slowness.map(v=>v.toFixed(2)).join(',')+'; nodes '+nodes0+' -> '+c.graph.nodes.length);
 const r2=c.fitEmbedding({});
 assert(r2.aucLearned===r1.aucLearned&&r2.aucHand===r1.aucHand&&r2.active===r1.active,'fit not deterministic');
 const f=c.fitEmbedding({force:true});assert(f.active&&c.emb.active,'force did not activate');
 // the metric is a metric on real signatures
 const sg=c.graph.nodes.map(n=>n.sig);
 for(let i=0;i<sg.length;i++){assert(c.sigDist(sg[i],sg[i])===0,'self distance');for(let j=0;j<sg.length;j++)assert(near(c.sigDist(sg[i],sg[j]),c.sigDist(sg[j],sg[i]),1e-9),'asymmetric')}
 assert(c.log.nodeOf.length===c.log.obs.length&&c.log.nodeOf.every(i=>i>=0&&i<c.graph.nodes.length),'observation->node index broken after embedding rebuild');
 for(const n of c.graph.nodes)for(const i of n.members)assert(c.sigDist(c.log.obs[i].sig,n.anchor)<=c.cfg.anchorFactor*c.cfg.nodeRadius+1e-9,'member outside anchor radius under learned metric');
 c.useHandMetric();
 assert(!c.emb.active&&mapSummary(c)===hand0,'switching back to the hand metric must reproduce the original map exactly');
 c.fitEmbedding({force:true});c.resetMap();
 assert(!c.emb.active&&c.log.frames.length===0&&c.graph.nodes.length===0,'resetMap did not clear the embedding and frames');
});

// 20. physics regime: can thin, body-scale structure exist? (v8 fine-scale physics: yes; v6/v7 coarse physics: no)
await unit('thin structure (1-voxel bar, thin torus, 3 tiny blobs) persists 150 free steps under fine-scale physics, dissolves under coarse',()=>{
 const c=createCore({seed:1});
 const dseg=(x,y,z,a,b)=>{const ab=[b[0]-a[0],b[1]-a[1],b[2]-a[2]],ap=[x-a[0],y-a[1],z-a[2]];const t=Math.max(0,Math.min(1,(ap[0]*ab[0]+ap[1]*ab[1]+ap[2]*ab[2])/(ab[0]**2+ab[1]**2+ab[2]**2)));return Math.hypot(x-a[0]-t*ab[0],y-a[1]-t*ab[1],z-a[2]-t*ab[2])};
 const shapes={
  bar:paint(c,(x,y,z)=>dseg(x,y,z,[6,14,14],[22,14,14])<=1.0),
  thinTorus:paint(c,(x,y,z)=>(Math.hypot(x-14,y-14)-6)**2+(z-14)**2<=1.6*1.6),
  blobs:paint(c,(x,y,z)=>sphere(8,8,14,1.5)(x,y,z)||sphere(14,20,14,1.5)(x,y,z)||sphere(20,10,14,1.5)(x,y,z))
 };
 const fine=c.cfg.diffusion<.03, ratios={};
 for(const [k,f] of Object.entries(shapes)){
  const s=createCore({seed:1});s.field.set(f);const V0=s.fieldStats(s.field).solidCount,init=Float32Array.from(f);
  for(let i=0;i<150;i++)s.simulate({learn:false,measure:false});
  ratios[k]={r:s.fieldStats(s.field).solidCount/V0,iou:s.iou(s.field,init),topo:topo(s.signature(s.field)),topo0:topo(s.signature(init))};
 }
 for(const [k,v] of Object.entries(ratios)){
  if(fine){assert(v.r>=.8&&v.r<=1.25&&v.iou>=.8,k+' did not persist: ratio '+v.r.toFixed(2)+' iou '+v.iou.toFixed(2));assert(v.topo===v.topo0,k+' changed topology '+v.topo0+' -> '+v.topo);}
  else assert(v.r<.5,k+' should dissolve under coarse physics, ratio '+v.r.toFixed(2));
 }
 // the world must stay editable: carve removes thin matter, pulse creates matter where there is none
 const e=createCore({seed:1});e.field.set(shapes.bar);const b=e.fieldStats(e.field).solidCount;
 e.inject('carve',{cx:14,cy:14,cz:14,strength:1.5});for(let i=0;i<40;i++)e.simulate({learn:false,measure:false});
 if(fine)assert(e.fieldStats(e.field).solidCount<b,'carve did not remove thin matter');
 const p=createCore({seed:1});p.field.fill(0);p.inject('pulse');for(let i=0;i<80;i++)p.simulate({learn:false,measure:false});
 assert(p.fieldStats(p.field).solidFrac>=.003,'pulse nucleated nothing');
});

// 21. action granularity: under fine-scale physics a width-.5 action edits exactly one voxel of thin structure and the learned
// model predicts multi-voxel narrow edits (it never trained on narrow actions); the default wide pulse swamps body-scale features.
await unit('narrow actions edit single voxels of a thin bar; learned model predicts narrow multi-edits; wide pulse swamps the feature',()=>{
 const c=createCore({seed:1});if(c.cfg.diffusion>=.03)return true; // coarse physics has no thin structure to edit
 const bar=paint(c,(x,y,z)=>Math.hypot(y-14,z-14)<=1.0&&x>=6&&x<=22), V0=bar.reduce((s,v)=>s+(v>.5?1:0),0);
 const count=(f,g)=>{let a=0,r=0;for(let i=0;i<c.COUNT;i++){const p=f[i]>.5,q=g[i]>.5;if(q&&!p)a++;if(p&&!q)r++}return {a,r}};
 // one narrow pulse next to the bar adds exactly that voxel; one narrow carve on the bar tip removes exactly that voxel
 const e=createCore({seed:1});e.field.set(bar);e.inject('pulse',{cx:14,cy:16,cz:14,strength:.85,width:.5});
 for(let i=0;i<25;i++)e.simulate({learn:false,measure:false});
 let d=count(bar,e.field);assert(d.a===1&&d.r===0&&e.field[e.IDX(14,16,14)]>.5,'narrow pulse footprint +'+d.a+' -'+d.r);
 const f=createCore({seed:1});f.field.set(bar);f.inject('carve',{cx:22,cy:14,cz:14,strength:.85,width:.5});
 for(let i=0;i<25;i++)f.simulate({learn:false,measure:false});
 d=count(bar,f.field);assert(d.a===0&&d.r===1&&f.field[f.IDX(22,14,14)]<=.5,'narrow carve footprint +'+d.a+' -'+d.r);
 // the default wide pulse next to the same bar adds far more matter than the bar holds
 const w=createCore({seed:1});w.field.set(bar);w.inject('pulse',{cx:14,cy:16,cz:14,strength:.85});
 for(let i=0;i<25;i++)w.simulate({learn:false,measure:false});
 d=count(bar,w.field);assert(d.a>V0,'wide pulse added only '+d.a+' voxels (bar has '+V0+')');
 // learned model (trained like the eval protocol on wide actions only) vs truth for 24 narrow additive edits sculpting the bar
 const L=createCore({seed:1});L.reset();const kinds=['pulse','wave','noise','carve'];let k=0;
 for(let s=0;s<300;s++){if(s%20===0)L.inject(kinds[k++%4],{cx:8,cy:12,cz:13});L.simulate()}
 const drive=new Float32Array(L.COUNT),rs=((n)=>{let a=n;return()=>{a=(a*1103515245+12345)&0x7fffffff;return a/0x7fffffff}})(5);
 for(let n=0;n<24;n++){const cx=6+Math.floor(rs()*17),cy=12+Math.floor(rs()*5),cz=12+Math.floor(rs()*5),sg=bar[L.IDX(cx,cy,cz)]>.5?-1:1;
  for(let z=cz-3;z<=cz+3;z++)for(let y=cy-3;y<=cy+3;y++)for(let x=cx-3;x<=cx+3;x++)drive[L.IDX(x,y,z)]+=sg*.85*Math.exp(-((x-cx)**2+(y-cy)**2+(z-cz)**2)/.5)}
 const T=L.trueState();T.field.set(bar);T.drive=Float32Array.from(drive);T.wave=null;
 const M=L.modelState();M.field.set(bar);M.drive=Float32Array.from(drive);M.wave=null;
 for(let i=0;i<25;i++){L.trueStep(T);L.modelStep(L.learners.main,M)}
 const iouP=L.iou(M.field,T.field),iouN=L.iou(bar,T.field);
 assert(iouP>=.95&&iouP>iouN,'learned model IoU vs truth '+iouP.toFixed(3)+' (nothing-happens '+iouN.toFixed(3)+')');
});

// 22. voxel-edit actions in the planner: candidates come from the target difference, imagination == reality, and the shipped
// planner morphs one thin structure into another (existing wide menu cannot), with the oracle and with the learned model.
await unit('voxel-edit candidates: from the target difference, deterministic, nested, imagined drive == applied drive',()=>{
 const c=createCore({seed:1});
 const A=paint(c,(x,y,z)=>Math.hypot(y-14,z-14)<=1.0&&x>=6&&x<=22), B=paint(c,(x,y,z)=>Math.hypot(y-18,z-14)<=1.0&&x>=6&&x<=22);
 c.seedField();c.field.set(A);const tg=c.customTarget(B,'bent');
 assert(tg.kind==='custom'&&tg.solid>0&&tg.pts.length===tg.solid&&tg.field[tg.pts[0]]===1,'customTarget fields');
 const e1=c.editCandidates(tg),e2=c.editCandidates(tg);
 assert(e1.length>=3&&JSON.stringify(e1)===JSON.stringify(e2),'edit menu empty or not deterministic');
 const cs=c.candidates(tg,.85);assert(cs[cs.length-1].type==='none'&&cs.filter(x=>x.type==='edit').length===e1.length,'menu must end with none and include the edit sets');
 for(const e of e1){
  assert(e.k===e.prims.length&&e.k<=c.cfg.brushMax,'edit size '+e.k);
  for(const p of e.prims){const id=c.IDX(p.cx,p.cy,p.cz);assert(p.width===c.cfg.brushWidth&&p.strength===c.cfg.brushStrength,'edit prim parameters');
   assert(p.type==='pulse'?(tg.field[id]>.5&&A[id]<=.5):(A[id]>.5&&tg.field[id]<=.5),e.mode+' edit at a voxel that does not differ from the target')}
 }
 const grow=e1.filter(e=>e.mode==='grow').sort((a,b)=>a.k-b.k);assert(grow.length>=2,'grow sets');
 for(let i=1;i<grow.length;i++)assert(JSON.stringify(grow[i].prims.slice(0,grow[i-1].k))===JSON.stringify(grow[i-1].prims),'grow sets are not nested');
 for(const e of e1){c.seedField();c.field.set(A);const dr=c.candDrive(e);c.applyAction(e);
  for(let i=0;i<c.COUNT;i++)assert(c.drive[i]===dr[i],'imagined drive differs from the applied drive at '+i)}
 const off=createCore({seed:1,brush:false});off.seedField();off.field.set(A);
 assert(off.candidates(off.customTarget(B,'bent'),.85).every(x=>x.type!=='edit'),'brush:false still offers edits');
});
await unit('shipped planner morphs a thin bar into a displaced thin bar with voxel edits (oracle and learned) and not with the wide menu',()=>{
 if(createCore({seed:1}).cfg.diffusion>=.03)return true; // coarse physics cannot hold thin structure at all
 const mk=(o)=>createCore(Object.assign({seed:1},o||{}));
 const bar=(c,yc)=>paint(c,(x,y,z)=>Math.hypot(y-yc,z-14)<=1.0&&x>=6&&x<=22);
 const run=(strategy,o,train)=>{
  const c=mk(o);if(train){c.reset();const kinds=['pulse','wave','noise','carve'];let k=0;for(let s=0;s<300;s++){if(s%20===0)c.inject(kinds[k++%4],{cx:8,cy:12,cz:13});c.simulate()}}
  const A=bar(c,14),B=bar(c,18),tg=c.customTarget(B,'bar'),rs=()=>.5; // rs is only used by the 'random' strategy
  c.seedField();c.field.set(A);const init=c.iou(c.field,B);let edits=0;
  for(let i=0;i<16;i++)edits+=c.planStep(tg,strategy,.85,rs).edits;
  const fin=c.iou(c.field,B);for(let i=0;i<20;i++)c.simulate({learn:false,measure:false});
  return {init,fin,hold:c.iou(c.field,B),edits};
 };
 const o=run('oracle'),w=run('oracle',{brush:false}),l=run('learned',null,true);
 assert(o.fin>=.9&&o.hold>=.9,'oracle+edits reached IoU '+o.fin.toFixed(2)+' hold '+o.hold.toFixed(2)+' (start '+o.init.toFixed(2)+')');
 assert(l.fin>=.8&&l.hold>=.8,'learned+edits reached IoU '+l.fin.toFixed(2)+' hold '+l.hold.toFixed(2));
 assert(w.fin<.6&&o.fin>w.fin+.3,'wide menu reached IoU '+w.fin.toFixed(2)+' (edits '+o.fin.toFixed(2)+')');
 assert(o.edits>0&&w.edits===0,'edit counting');
});

const hasFollow=typeof createCore({seed:1}).followSequence==='function';
const poseFrames=(names)=>names.map(n=>{const b=fs.readFileSync(path.join(here,'poses',n+'.f32'));return Float32Array.from(new Float32Array(b.buffer,b.byteOffset,b.byteLength/4))});
await unit('customTarget screen:false skips the sustainability sim and reports sustain/feasible as null; default keeps it',()=>{
 if(!hasFollow)return true;
 const c=createCore({seed:1}), f=poseFrames(['walk_0_thin'])[0];
 const a=c.customTarget(f,'x',{screen:false}), b=c.customTarget(f,'x');
 assert(a.sustain===null&&a.feasible===null&&a.solid===b.solid&&a.pts.length===b.pts.length,'screen:false result');
 assert(typeof b.sustain==='number'&&typeof b.feasible==='boolean','default screening missing');
});
await unit('followSequence on real MotionBricks poses: acquires frame 0, tracks later frames with the oracle, does nothing without actions, rejects bad input',async()=>{
 if(!hasFollow)return true; // v7 has no streaming
 if(createCore({seed:1}).cfg.diffusion>=.03)return true; // coarse physics cannot hold body poses
 const mk=()=>createCore({seed:1,dreamOracle:false}), frames=poseFrames(['walk_0_thin','walk_16_thin','walk_32_thin']);
 const o=await mk().followSequence(frames,{strategy:'oracle',cyclesPerFrame:4});
 assert(o.frames===3&&o.per.length===3,'frame count '+o.frames);
 assert(o.initIoU<.3&&o.acquireIoU>=.9,'acquire '+o.initIoU+' -> '+o.acquireIoU+' in '+o.acquireCycles);
 assert(o.meanAfterIoU>=.9&&o.minAfterIoU>=.8,'oracle following mean '+o.meanAfterIoU+' min '+o.minAfterIoU);
 assert(o.meanLagIoU<o.meanAfterIoU,'lag '+o.meanLagIoU+' should be below after '+o.meanAfterIoU+' (frames change between arrivals)');
 const n=await mk().followSequence(frames,{strategy:'none',cyclesPerFrame:4});
 assert(n.edits===0&&n.meanAfterIoU<.5,'strategy none edits '+n.edits+' mean '+n.meanAfterIoU);
 const s=await mk().followSequence(frames,{strategy:'oracle',stride:2,cyclesPerFrame:1,acquireMax:0});
 assert(s.frames===2&&s.acquireCycles===0,'stride/acquireMax handling '+s.frames+' '+s.acquireCycles);
 let e1='',e2='';
 try{await mk().followSequence([],{})}catch(e){e1=e.message}
 try{await mk().followSequence([new Float32Array(10)],{})}catch(e){e2=e.message}
 assert(/no frames/.test(e1)&&/must have/.test(e2),'bad input not rejected: "'+e1+'" / "'+e2+'"');
});
await unit('live MotionBricks sidecar (skipped when not running): generated walk->sit frames are followed by the learned planner',async()=>{
 if(!hasFollow)return true;
 if(createCore({seed:1}).cfg.diffusion>=.03)return true;
 const url=arg('sidecar','http://127.0.0.1:8766');
 let h=null;try{h=await (await fetch(url+'/health',{signal:AbortSignal.timeout(1500)})).json()}catch(e){}
 if(!h||!h.ok){rows.push(['unit','skip','live sidecar test','sidecar not reachable at '+url+' (start sidecar\\mb_sidecar.py to run it)']);return true}
 const d=await (await fetch(url+'/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({context:{clip:'walk',start:60},target:{clip:'sit_on_chair',frame:40,dx:.6},tokens:8,fid:'thin'})})).json();
 assert(d.n===28&&d.frames===32,'sidecar reply '+d.n+' '+d.frames);
 const COUNT=28**3, raw=Buffer.from(d.data,'base64');assert(raw.length===d.frames*COUNT,'payload '+raw.length);
 const frames=[];for(let f=0;f<d.frames;f+=4)frames.push(Float32Array.from(raw.subarray(f*COUNT,(f+1)*COUNT)));
 assert(frames.every(f=>f.some(v=>v>.5)),'a streamed frame is empty');
 const c=createCore({seed:7,dreamOracle:false});c.reset();const kinds=['pulse','wave','noise','carve'];let k=0;for(let s=0;s<300;s++){if(s%20===0)c.inject(kinds[k++%4],{cx:8,cy:12,cz:13});c.simulate()}
 const r=await c.followSequence(frames,{strategy:'learned',cyclesPerFrame:2});
 assert(r.acquireIoU>=.85,'learned acquire '+r.acquireIoU+' in '+r.acquireCycles);
 assert(r.meanAfterIoU>=.9&&r.meanAfterIoU>r.meanFrozenIoU+.3,'learned following mean '+r.meanAfterIoU+' vs frozen '+r.meanFrozenIoU);
});

// ---- v9 arena: navigator (pure geometry) ----
const hasNav=typeof createNavigator==='function';
await unit('navigator: route-length field (free space ~ Euclid, a wall makes the route longer, goal in an obstacle / outside the arena is flagged)',()=>{
 if(!hasNav)return true;
 const nav=createNavigator({});nav.setGoal(8,0);
 for(const [x,z] of [[0,0],[3,2],[-2,-3],[6,6]]){
  const e=Math.hypot(8-x,z), d=nav.distAt(x,z);assert(d>=e*.97&&d<=e*1.09+.3,'free-space route length '+d.toFixed(2)+' vs Euclid '+e.toFixed(2)+' at '+x+','+z);
 }
 const before=nav.distAt(0,0);nav.addWall(4,0,.3,3);
 const after=nav.distAt(0,0);assert(after>before+1.5,'wall must lengthen the route: '+before.toFixed(2)+' -> '+after.toFixed(2));
 assert(!isFinite(nav.distAt(4,0)),'inside the wall must be unreachable');
 nav.setGoal(4,0);assert(nav.planYaw({x:0,z:0,h:Math.PI/2}).blocked===true&&nav.reachable===false,'goal inside a wall must be reported blocked');
 nav.setGoal(99,0);assert(nav.planYaw({x:0,z:0,h:Math.PI/2}).blocked===true,'goal outside the arena must be reported blocked');
 let threw=0;for(const f of [()=>nav.setGoal(NaN,0),()=>nav.addPillar(0,0,0),()=>nav.addPillar(Infinity,0,1),()=>nav.addWall(0,0,1,-1)]){try{f()}catch(e){threw++}}
 assert(threw===4,'invalid input must throw ('+threw+'/4)');
});
await unit('navigator: yaw commands steer towards the goal, arrive detection, toggle, removal',()=>{
 if(!hasNav)return true;
 const nav=createNavigator({});nav.setGoal(6,0);const P=Math.PI/2; // at the origin facing +x (heading pi/2)
 const straight=nav.planYaw({x:0,z:0,h:P});assert(Math.abs(straight.yaw)<=.1+1e-9,'goal straight ahead -> small yaw, got '+straight.yaw);
 nav.setGoal(0,-6); // z < 0 is the LEFT of a body facing +x
 const left=nav.planYaw({x:0,z:0,h:P});assert(left.yaw>=.3-1e-9&&left.dz<0,'goal on the left -> positive yaw (left) and dz<0, got '+left.yaw+' '+left.dz);
 nav.setGoal(0,6);const right=nav.planYaw({x:0,z:0,h:P});assert(right.yaw<=-.3+1e-9&&right.dz>0,'goal on the right -> negative yaw and dz>0, got '+right.yaw+' '+right.dz);
 nav.setGoal(-3.5,0);const behind=nav.planYaw({x:0,z:0,h:P});assert(Math.abs(behind.yaw)>=.4-1e-9,'goal behind -> turns at the maximum rate, got '+behind.yaw);
 nav.setGoal(.3,.2);const arr=nav.planYaw({x:0,z:0,h:P});assert(arr.arrived&&near(arr.along,.3,1e-9)&&near(arr.right,.2,1e-9),'arrival: '+JSON.stringify(arr));
 // obstacles on the line to the goal: the planner leaves the straight line; with the toggle off it does not, but the path is still judged against the real obstacle
 nav.setGoal(8,0);nav.addPillar(3,0,.6);
 const early=nav.planYaw({x:0,z:0,h:P});assert(!early.risk&&isFinite(early.cost)&&early.cost>nav.distAt(0,0)-1.2,'pillar 3 m ahead: a clear arc exists, route cost accounts for the detour, got '+JSON.stringify(early)); // dead ahead is a symmetric choice: the commitment to a side may come later (the live test checks the detour)
 const detour=nav.planYaw({x:1.2,z:0,h:P});assert(Math.abs(detour.yaw)>=.2&&detour.risk===true&&detour.clearance>0,'pillar just ahead (every arc ends in the inflated zone) -> safest arc, flagged risk, still outside the pillar, got '+JSON.stringify(detour));
 nav.setEnabled(false);const off=nav.planYaw({x:1.2,z:0,h:P});assert(Math.abs(off.yaw)<=.1+1e-9,'obstacles off -> goes straight, got '+off.yaw);
 const through=nav.pathStats([[0,0,0,P],[3,0,0,P],[6,0,0,P]]);assert(through.collisions===1&&through.minClearance<0,'a path through a disabled obstacle must still count as a collision: '+JSON.stringify(through));
 nav.setEnabled(true);assert(nav.removeNear(3.2,.1)===true&&nav.obstacles.length===0&&nav.removeNear(3,0)===false,'removeNear');
});
await unit('navigator gates: hurdle/bar are walls the planner crosses at a cost; limits, normals, facing and goal side decide gatePlan; judgeGates reads joint heights',()=>{
 if(!hasNav)return true;
 const nav0=createNavigator({}), P=Math.PI/2, mk=()=>{const n=createNavigator({});n.setGoal(10,0);return n};
 let threw=0;for(const f of [()=>mk().addGate('lava',5,0,.5,1,0),()=>mk().addGate('hurdle',5,0,0,1,0),()=>mk().addGate('hurdle',5,0,.5,.7,.7),()=>mk().addGate('hurdle',NaN,0,.5,1,0)]){try{f()}catch(e){threw++}}
 assert(threw===4,'invalid gates must throw ('+threw+'/4)');
 // route length: a wall with the same footprint forces the long way round, a passable gate is crossed for the crossing penalty only
 const wall=mk();wall.addWall(5,0,.05,2.5);const gate=mk();const gi=gate.addGate('hurdle',5,0,.5,1,0);const free=mk();
 const dw=wall.distAt(0,0), dg=gate.distAt(0,0), df=free.distAt(0,0);
 assert(dw>df+1.5&&dg<dw-.5&&dg>=df+.9&&dg<=df+3.2,'route length free '+df.toFixed(2)+' / gate '+dg.toFixed(2)+' / wall '+dw.toFixed(2));
 gate.setAllowGates(false);assert(Math.abs(gate.distAt(0,0)-dw)<.15,'allowGates=false must make the gate a plain wall: '+gate.distAt(0,0).toFixed(2)+' vs '+dw.toFixed(2));gate.setAllowGates(true);
 const tooHigh=mk();tooHigh.addGate('hurdle',5,0,1.2,1,0);assert(Math.abs(tooHigh.distAt(0,0)-dw)<.15,'a hurdle above the measured limit is a plain wall');
 const lowBar=mk();lowBar.addGate('bar',5,0,1.2,1,0);assert(Math.abs(lowBar.distAt(0,0)-dw)<.15,'a bar below the measured limit is a plain wall');
 const okBar=mk();okBar.addGate('bar',5,0,1.6,1,0);assert(okBar.distAt(0,0)<dw-.5,'a bar at 1.6 m is crossable');
 // the planner heads for the corridor (small yaw) instead of the wall end, from a pose off the axis
 const pl=gate.planYaw({x:0,z:1.2,h:P});assert(pl.yaw<=0+1e-9&&!pl.blocked,'off-axis pose must steer back towards the corridor, got '+JSON.stringify(pl));
 // gatePlan: faces + lined up + goal behind
 const g1=gate.gatePlan({x:3.5,z:.1,h:P});assert(g1&&g1.index===gi&&near(g1.u,1.5,1e-9)&&g1.side===-1&&Math.abs(g1.err)<1e-9,'gatePlan '+JSON.stringify(g1&&{u:g1.u,side:g1.side,err:g1.err}));
 assert(gate.gatePlan({x:3.5,z:2,h:P})===null,'outside the corridor lateral band -> no gate');
 assert(gate.gatePlan({x:3.5,z:0,h:P+1.5})===null,'not facing the gate -> none');
 assert(gate.gatePlan({x:7,z:0,h:P})===null,'goal on the same side as the pose -> none');
 gate.setEnabled(false);assert(gate.gatePlan({x:3.5,z:0,h:P})===null,'obstacles off -> none');gate.setEnabled(true);
 // gateSteer: a unicycle (heading change = 0.97 x yaw, 1.07 m chord per chunk) started off-axis and misaligned converges onto the gate axis, facing it
 {
  let q={x:0,z:.7,h:P-.45};const ch=[];
  for(let k=0;k<3;k++){
   const gp=gate.gatePlan(q);assert(gp,'gate must be planned at step '+k+' '+JSON.stringify(q));
   const s=gate.gateSteer(q,gp);assert(Math.abs(s.yaw)<=nav0.cfg.maxYaw+1e-9&&near(Math.hypot(s.dx,s.dz),1.1,1e-9),'steer command '+JSON.stringify(s));
   const hc=q.h+s.yaw*.97/2;q={x:q.x+1.07*Math.sin(hc),z:q.z+1.07*Math.cos(hc),h:q.h+s.yaw*.97};ch.push([+q.x.toFixed(2),+q.z.toFixed(2),+q.h.toFixed(2)]);
  }
  assert(Math.abs(q.z)<.35&&Math.abs(gate.angDiff(q.h,P))<.3,'3 chunks of gate steering must line up: '+JSON.stringify(ch));
 } // paths through a passable gate are judged by judgeGates, not by distance
 assert(gate.pathStats([[3,0,0,P],[5,0,0,P],[7,0,0,P]]).collisions===0,'passable gate must not count as a root collision');
 const wst=mk();wst.addGate('hurdle',5,0,1.2,1,0);assert(wst.pathStats([[3,0,0,P],[5,0,0,P],[7,0,0,P]]).collisions===1,'a non-passable gate is a wall for pathStats');
 // judgeGates on joint heights: 30 joints, head = 'Head'
 const names=Array.from({length:30},(_,k)=>k===10?'Head':'J'+k), pose=(x,y)=>names.map((n,k)=>[x,y+(k?0:0),0]);
 const hur=mk();hur.addGate('hurdle',5,0,.5,1,0);
 let r=hur.judgeGates([pose(2,1),pose(5,.9),pose(8,.2)],names)[0];assert(r.reached&&r.cleared&&near(r.margin,.30,1e-9),'hurdle cleared (head radius .10 sets the margin): '+JSON.stringify(r));
 r=hur.judgeGates([pose(2,1),pose(5,.5),pose(8,.2)],names)[0];assert(r.reached&&!r.cleared&&near(r.margin,-.10,1e-9),'hurdle touched: '+JSON.stringify(r));
 r=hur.judgeGates([pose(2,1),pose(8,.2)],names)[0];assert(!r.reached&&r.margin===null&&!r.cleared,'never reached: '+JSON.stringify(r));
 const bar=mk();bar.addGate('bar',5,0,1.6,1,0);
 r=bar.judgeGates([pose(5,1.3)],names)[0];assert(r.cleared&&near(r.margin,.20,1e-9),'bar cleared by a low body: '+JSON.stringify(r));
 r=bar.judgeGates([pose(5,1.65)],names)[0];assert(!r.cleared&&r.margin<0,'bar hit: '+JSON.stringify(r));
 // gateMarginsVox: one occupied voxel (n=28, voxel .08, y0 0; centre of ix/iz = 13.5) placed in the egocentric frame; orientation conventions: facing +x at h=pi/2 (right = +z), facing +z at h=0 (right = -x)
 {
  const n=28, vox=(ix,iy,iz)=>{const a=new Uint8Array(n*n*n);a[(iz*n+iy)*n+ix]=1;return a}, m=(nav,a,root)=>nav.gateMarginsVox(a,n,.08,0,root);
  const g1=mk();g1.addGate('hurdle',5,0,.5,1,0); // wall plane x = 5
  let mv=m(g1,vox(24,10,14),[4.2,0,0,P]).get(0);assert(near(mv,.8-.04-.5,1e-9),'voxel 0.84 m ahead of a body facing +x lands on the wall plane: '+mv);
  assert(m(g1,vox(24,10,14),[4.2,0,0,0]).size===0,'the same voxel of a body facing +z is 0.84 m along z, not at the wall');
  mv=m(g1,vox(14,10,24),[5.84,0,0,0]).get(0);assert(near(mv,.26,1e-9),'a voxel 0.84 m to the right of a body facing +z is at x - 0.84: '+mv);
  assert(m(g1,vox(14,10,24),[5.84,0,0,P]).size===0,'to the right of a body facing +x is +z, not at the wall');
  const g2=mk();g2.addGate('bar',5,0,1.6,1,0);mv=m(g2,vox(24,19,14),[4.2,0,0,P]).get(0);assert(near(mv,1.6-(19*.08+.04),1e-9)&&mv>0,'bar: voxel top face under the bar: '+mv);
  assert(m(g2,vox(24,20,14),[4.2,0,0,P]).get(0)<0,'bar: voxel at 1.6 m is inside the bar');
  assert(m(g1,vox(24,10,14),[40,0,0,P]).size===0,'gates far from the body are skipped');
 } rows.push(['info','','gate route lengths','free '+df.toFixed(2)+' m, through the gate '+dg.toFixed(2)+' m, around a plain wall '+dw.toFixed(2)+' m']);
});
// ---- v9 arena: live run against the real sidecar (skipped visibly when it is not running) ----
async function sidecarUp(){const url=arg('sidecar','http://127.0.0.1:8766');let h=null;try{h=await (await fetch(url+'/health',{signal:AbortSignal.timeout(1500)})).json()}catch(e){}
 let chain=false;if(h&&h.ok){try{const r=await fetch(url+'/chain/end',{method:'POST',headers:{'Content-Type':'application/json'},body:'{"session":"x"}'});chain=r.ok}catch(e){}}
 return {url,up:!!(h&&h.ok),chain}}
await unit('arena live (skipped when the sidecar with /chain is not running): walks to a goal around a pillar without touching it; with obstacles off it walks through',async()=>{
 if(!hasNav)return true;
 const sc=await sidecarUp();if(!sc.up||!sc.chain){rows.push(['unit','skip','arena live test','sidecar with /chain endpoints not reachable at '+sc.url+' (restart sidecar\\mb_sidecar.py)']);return true}
 const client=createSidecarClient(sc.url);
 const mk=en=>{const n=createNavigator({});n.setGoal(10,0);n.addPillar(5.5,0,.6);n.setEnabled(en);return n};
 const on=await arenaRun(mk(true),client,{decode:false}),zmax=r=>Math.max(...r.roots.map(q=>Math.abs(q[2])));
 assert(on.arrived&&on.goalDist<1.0,'obstacles on: arrived='+on.arrived+' goalDist '+on.goalDist+' reason '+on.reason);
 assert(on.collisions===0&&on.minClearance>=.45,'obstacles on: collisions '+on.collisions+' minClearance '+on.minClearance);
 assert(zmax(on)>.5,'obstacles on: must detour sideways, max |z| '+zmax(on).toFixed(2));
 assert(on.maxCtxErrCm<5&&on.clippedFrames===0,'generation quality: ctx err '+on.maxCtxErrCm+' cm, clipped '+on.clippedFrames);
 const off=await arenaRun(mk(false),client,{decode:false});
 assert(off.arrived&&off.collisions>0&&zmax(off)<1.0,'obstacles off: arrived='+off.arrived+' collisions '+off.collisions+' max |z| '+zmax(off).toFixed(2));
 rows.push(['info','',  'arena live numbers','on: '+on.chunks+' chunks, '+on.frames+' frames, goalDist '+on.goalDist+', minClearance '+on.minClearance+', max|z| '+zmax(on).toFixed(2)+', ctxErr '+on.maxCtxErrCm+' cm, gen '+on.genMs+' ms | off: collisions '+off.collisions+', max|z| '+zmax(off).toFixed(2)]);
});
await unit('arena live: stop / maxChunks / blocked goal / bad input are reported, not crashed',async()=>{
 if(!hasNav)return true;
 const sc=await sidecarUp();if(!sc.up||!sc.chain)return true;
 const client=createSidecarClient(sc.url), mk=()=>{const n=createNavigator({});n.setGoal(10,0);return n};
 let polls=0;const st=await arenaRun(mk(),client,{decode:false,stop:()=>++polls>2});assert(st.reason==='stopped'&&st.chunks>=1&&st.chunks<=4,'stop: '+st.reason+' '+st.chunks);
 const mc=await arenaRun(mk(),client,{decode:false,maxChunks:3});assert(mc.reason==='maxChunks'&&mc.chunks===3&&!mc.arrived,'maxChunks: '+mc.reason+' '+mc.chunks);
 const nb=mk();nb.addPillar(10,0,1);const bl=await arenaRun(nb,client,{decode:false});assert(/^blocked/.test(bl.reason)&&bl.chunks===0,'blocked goal: '+bl.reason+' '+bl.chunks);
 let e1='',e2='';try{await arenaRun(createNavigator({}),client,{})}catch(e){e1=e.message}
 try{await arenaRun(mk(),client,{clip:'nope',decode:false})}catch(e){e2=e.message}
 assert(/goal/.test(e1)&&/clip/.test(e2),'bad input: "'+e1+'" / "'+e2+'"');
 const dec=await arenaRun(mk(),client,{maxChunks:1,tokens:6}); // decoded frames are Float32Array 28^3
 assert(dec.list[0].frames.length===20&&dec.list[0].frames[0].length===28**3&&dec.list[0].frames.every(f=>f.some(v=>v>.5)),'decoded frames');
});

// ---- arena gates live: the body jumps a hurdle on real MotionBricks chunks; the judge reads the REAL joint positions the sidecar returns ----
await unit('arena gates live (skipped without the sidecar behaviour clips): hurdle jumped with a measured margin; gates off = walks around; obstacles off = walks through and hits',async()=>{
 if(!hasNav)return true;
 const sc=await sidecarUp();if(!sc.up||!sc.chain)return true;
 const h=await (await fetch(sc.url+'/health')).json();if(!h.clips.hurdle_jump){rows.push(['unit','skip','arena gates live','sidecar has no hurdle_jump clip (restart sidecar\\mb_sidecar.py)']);return true}
 const client=createSidecarClient(sc.url);
 const mk=(en,allow)=>{const n=createNavigator({});n.setGoal(11,0);n.addGate('hurdle',6.5,0,.6,1,0);n.setEnabled(en);n.setAllowGates(allow);return n};
 const jump=await arenaRun(mk(true,true),client,{decode:false});
 const g=jump.gates[0];
 assert(jump.arrived&&jump.goalDist<1.0,'hurdle: arrived='+jump.arrived+' goalDist '+jump.goalDist+' reason '+jump.reason);
 assert(g&&g.ran!==false&&g.inWindow&&g.reached&&g.cleared&&Math.abs(g.headingErr)<.3,'hurdle must be jumped, lined up within .3 rad: '+JSON.stringify(g));
 assert(jump.collisions===0,'passable gate: no root collision, got '+jump.collisions);
 assert(g.source==='joints'&&g.marginVox!==null&&Math.abs(g.marginVox-g.margin)<.12&&(g.marginVox>=0)===g.cleared,'voxel judge (0.08 m voxels, the judge of the learned backend) must agree with the exact joint judge within 0.12 m: '+JSON.stringify(g));
 const around=await arenaRun(mk(true,false),client,{decode:false});
 assert(around.arrived&&around.gates[0].ran===false&&Math.max(...around.roots.map(q=>Math.abs(q[2])))>2.5,'gates off: must walk around the 5 m wide wall, max |z| '+Math.max(...around.roots.map(q=>Math.abs(q[2]))).toFixed(2)+' ran '+around.gates[0].ran);
 const through=await arenaRun(mk(false,true),client,{decode:false,maxChunks:12});
 assert(through.gates[0].reached&&!through.gates[0].cleared,'obstacles off: the body walks into the hurdle: '+JSON.stringify(through.gates[0]));
  // overhead bar (bottom 1.6 m): the body ducks; the same bar with the gates disabled is walked around, with the planner ignoring obstacles the head hits it
 const mkb=(en,allow)=>{const n=createNavigator({});n.setGoal(11,0);n.addGate('bar',6.5,0,1.6,1,0);n.setEnabled(en);n.setAllowGates(allow);return n};
 const duck=await arenaRun(mkb(true,true),client,{decode:false});const b=duck.gates[0];
 assert(duck.arrived&&duck.goalDist<1.0,'bar: arrived='+duck.arrived+' goalDist '+duck.goalDist+' reason '+duck.reason);
 assert(b&&b.ran!==false&&b.inWindow&&b.reached&&b.cleared&&Math.abs(b.headingErr)<.3,'bar must be ducked, lined up within .3 rad: '+JSON.stringify(b));
 assert(b.marginVox!==null&&Math.abs(b.marginVox-b.margin)<.12&&b.marginVox>=0,'bar: voxel judge agrees with the joint judge: '+JSON.stringify(b));
 const hit=await arenaRun(mkb(false,true),client,{decode:false,maxChunks:12});
 assert(hit.gates[0].reached&&!hit.gates[0].cleared,'obstacles off: the head hits the bar: '+JSON.stringify(hit.gates[0]));
 rows.push(['info','','bar live numbers','duck: start distance '+b.u+' m, heading error '+b.headingErr+' rad, margin '+b.margin+' m (voxel judge '+b.marginVox+'), '+duck.chunks+' chunks | obstacles off: margin '+hit.gates[0].margin+' m']);
 rows.push(['info','','hurdle live numbers','jump: start distance '+g.u+' m, heading error '+g.headingErr+' rad, margin '+g.margin+' m (voxel judge '+g.marginVox+'), '+jump.chunks+' chunks, ctxErr '+jump.maxCtxErrCm+' cm | around: '+around.chunks+' chunks | through: margin '+through.gates[0].margin+' m']);
});
// ---- learned pose + motion model in the sidecar (ONNX); skipped visibly when the sidecar has no learned model ----
await unit('learned model live (skipped when the sidecar has no learned model): /learned frames are followed by the clay and reported against MotionBricks',async()=>{
 if(!hasFollow)return true;
 if(createCore({seed:1}).cfg.diffusion>=.03)return true;
 const url=arg('sidecar','http://127.0.0.1:8766');
 let h=null;try{h=await (await fetch(url+'/health',{signal:AbortSignal.timeout(1500)})).json()}catch(e){}
 if(!h||!h.ok||!h.learned){rows.push(['unit','skip','learned live test','sidecar not reachable at '+url+' or without a learned model ('+(h&&h.learned_error)+'); restart sidecar\\mb_sidecar.py after cpu_probe/export_onnx.py']);return true}
 const body={context:{clip:'walk',start:60},target:{clip:'sit_on_chair',frame:40,dx:.6},tokens:8,fid:'thin',compare:true};
 const d=await (await fetch(url+'/learned',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
 assert(d.n===28&&d.frames===32&&d.learned_from===4&&d.root.length===32,'reply '+d.n+' '+d.frames+' '+d.learned_from);
 const COUNT=28**3, raw=Buffer.from(d.data,'base64');assert(raw.length===d.frames*COUNT,'payload '+raw.length);
 assert(d.compare&&d.compare.iou.length===28&&d.compare.mean_iou>0&&d.compare.mean_iou<=1&&d.compare.root_final_cm>=0,'compare block '+JSON.stringify(d.compare&&{m:d.compare.mean_iou,r:d.compare.root_final_cm}));
 const frames=[];for(let f=0;f<d.frames;f+=4)frames.push(Float32Array.from(raw.subarray(f*COUNT,(f+1)*COUNT)));
 assert(frames.every(f=>f.some(v=>v>.5)),'a learned frame is empty');
 const c=createCore({seed:7,dreamOracle:false});c.reset();const kinds=['pulse','wave','noise','carve'];let k=0;for(let s=0;s<300;s++){if(s%20===0)c.inject(kinds[k++%4],{cx:8,cy:12,cz:13});c.simulate()}
 const r=await c.followSequence(frames,{strategy:'learned',cyclesPerFrame:2});
 assert(r.acquireIoU>=.85,'clay acquires the first learned frame: '+r.acquireIoU+' in '+r.acquireCycles);
 assert(r.meanAfterIoU>=.85&&r.meanAfterIoU>r.meanFrozenIoU+.2,'clay follows the learned frames: mean '+r.meanAfterIoU+' vs frozen '+r.meanFrozenIoU);
 rows.push(['info','','learned live numbers','learned vs MotionBricks mean IoU '+d.compare.mean_iou+', root '+d.compare.root_ade_cm+' cm mean / '+d.compare.root_final_cm+' cm final; clay vs learned frames '+r.meanAfterIoU+' (frozen '+r.meanFrozenIoU+'); learned rollout '+d.gen_ms+' ms']);
});

// ---- optional full exploration eval (slow) ----
if(process.argv.includes('--eval')){
 const seeds=arg('seeds','7,8').split(',').map(Number), cycles=+arg('cycles','16');
 const t0=Date.now();
 const c=createCore({seed:seeds[0]});
 const out=await c.runExploreEval({status:()=>{},yield:async()=>{}},{seeds,cycles,goals:2});
 console.log('\n'+c.formatExploreEval(out)+'\n(explore eval '+((Date.now()-t0)/1000).toFixed(0)+' s)\n');
 fs.writeFileSync(path.join(tmp,'explore_eval.json'),JSON.stringify(out,null,1));
 for(const [k,v] of Object.entries(out.checks))science('explore eval: '+k,v);
}

const w=Math.max(...rows.map(r=>r[2].length));
for(const r of rows)console.log(r[0].padEnd(6)+r[1].padEnd(5)+' '+r[2].padEnd(w)+'  '+r[3]);
console.log('\nunit failures: '+fatal+' | science check failures: '+sci);
process.exit(fatal?1:(sci?2:0));
