'use strict';
const assert=require('node:assert/strict');
const lab=require('./labs.js');
let checks=0;
function eq(a,b){assert.deepEqual(a,b);checks++;}
function close(a,b){assert.ok(Math.abs(a-b)<1e-10);checks++;}
const c={dp:4,tp:2,pp:2,m:8,zero:3};
const r=lab.training(c);
eq(r.state,7e9);eq(r.buffer_budget,7.25e9);eq(r.dp_sent,63e9);
eq(r.tp_sent,4294967296);eq(r.pp_replica_sent,268435456);eq(r.world,16);eq(r.global_batch,32);
eq(r.ticks,18);close(r.bubble,1/9);
for(let z=0;z<4;z++)eq(lab.training({...c,zero:z}).state,[28e9,12.25e9,9.625e9,7e9][z]);
eq(lab.schedule(2,2),[['F0','F1','.','.','B1','B0'],['.','F0','F1','B1','B0','.']]);
eq(lab.schedule(1,1),[['F0','B0']]);
const roof=lab.roofline(1,8);
eq(roof.kv,131072);eq(roof.resident,268435456);eq(roof.decode.bytes,14268566528);
eq(roof.prefill.flops,29772048498688);eq(roof.decode.flops,15074266112);
close(roof.decode.lower_bound_ms,14.268566528);
eq(lab.roofline(1,32).resident,4*roof.resident);
eq(lab.paging(2),{tables:{A:[0,2],B:[1]},live:4,slots:6,slack:2});
eq(lab.paging(2,true),{tables:{A:[0,2]},live:3,slots:4,slack:1});
const keys=[[1,2],[3,4],[5,6]],values=[[2,20],[4,40],[6,60]];
function dense(q,pos,h){
  const kh=Math.floor(h/2),scores=keys.slice(0,pos+1).map(k=>q*k[kh]);
  const max=Math.max(...scores),weights=scores.map(s=>Math.exp(s-max)),z=weights.reduce((a,b)=>a+b,0);
  return weights.reduce((n,w,j)=>n+w*values[j][kh],0)/z;
}
for(const size of [1,2,3,4,8])for(const pos of [0,1,2])for(const q of [-1000,-2,0,1,1000]){
  const out=lab.smallAttention(size,pos,q);
  out.forEach((x,h)=>close(x,dense(q,pos,h)));
}
eq(lab.smallAttention(2,2,0),[4,4,40,40]);
for(const f of [()=>lab.training({...c,dp:0}),()=>lab.training({...c,pp:3}),
  ()=>lab.training({...c,zero:4}),()=>lab.roofline(0,8),()=>lab.roofline(1,3),
  ()=>lab.paging(0),()=>lab.smallAttention(2,3,0)]){assert.throws(f);checks++;}
console.log(`PASS ${checks} JavaScript numeric assertions (no DOM/browser claims)`);
if(process.argv.includes('--json'))console.log(JSON.stringify({training:r,roofline:roof,paging:lab.paging(2),attention:lab.smallAttention(2,2,0)}));
