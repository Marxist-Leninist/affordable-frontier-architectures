(function(root){
'use strict';
const STOP=new Set('a an the is was has that of to by for at from its his her and out'.split(' '));
const BADN=new Set('The A An This That These Those In At During After Before According Since Following On When However No Without If'.split(' '));
const tokenize=s=>s.toLowerCase().match(/<[xy]>|[a-z][a-z0-9-]*/g)||[];
function stem(t){
 if(/ies$/.test(t)&&t.length>5)return t.slice(0,-3)+'y';
 if(/(?:ches|shes|sses|xes|zes)$/.test(t))return t.slice(0,-2);
 if(t.length>5&&t.endsWith('ing'))return t.slice(0,-3);
 if(t.length>4&&t.endsWith('ed'))return t.slice(0,-2);
 if(t.length>3&&t.endsWith('s')&&!t.endsWith('ss'))return t.slice(0,-1);
 return t;
}
function feats(s,kind){
 const t=tokenize(s),p=t.map(stem),x=new Map(),add=(k,v)=>x.set(k,Math.max(v,x.get(k)||0));
 for(let i=0;i<t.length;i++){
  const a=t[i],b=p[i];if(!STOP.has(a)&&a[0]!=='<'){
   add('w:'+a,1);add('s:'+b,.8);
   const w='^'+a+'$';
   for(let j=0;j+3<=w.length;j++)add('c:'+w.slice(j,j+3),.28);
   if(i&& !STOP.has(t[i-1])&&t[i-1][0]!=='<')add('b:'+p[i-1]+' '+b,.45);
  }
  if(kind==='role'){
   const d=t.indexOf('<y>'),area=i<d?'before':'after';
   if(a[0]!=='<')add(area+':'+b,.8);
   if(i)add('r:'+p[i-1]+' '+b,.75);
  }
 }
 return [...x.entries()];
}
function train(examples,kind){
 const categories=[...new Set(examples.map(x=>x[1]))].sort(),w=Object.fromEntries(categories.map(x=>[x,{}]));
 const xs=examples.map(([s,l])=>[feats(s,kind),l]);
 const learnedVocab={};for(const [ff] of xs)for(const [x] of ff)learnedVocab[x]=1;
 for(let cycle=0;cycle<24;cycle++)for(let j=0;j<xs.length;j++){
  const [a,y]=xs[(j+cycle*17)%xs.length];
  const scores=categories.map(l=>[l,a.reduce((acc,[f,v])=>acc+(w[l][f]||0)*v,0)]).sort((a,b)=>b[1]-a[1]);
  const best=scores.find(q=>q[0]!==y),yes=scores.find(q=>q[0]===y);
  if(yes[1]-best[1]>=1.5)continue;
  const delta=.35/Math.sqrt(a.length||1);
  for(const [f,v] of a){w[y][f]=(w[y][f]||0)+delta*v;w[best[0]][f]=(w[best[0]][f]||0)-delta*v;}
 }
 return {w,kind,learnedVocab};
}
function choose(m,s){
 const fs=feats(s,m.kind).filter(([k])=>m.learnedVocab[k]);
 if(!fs.length)return null;
 const w=Object.entries(m.w).map(([l,c])=>[l,fs.reduce((a,[k,v])=>a+(c[k]||0)*v,0)]).sort((a,b)=>b[1]-a[1]);
 if(w.length<2||w[0][1]<.15||w[0][1]-w[1][1]<.12)return null;
 return w[0][0];
}
function entities(s){
 const a=[...s.matchAll(/\b[A-Z][a-z]{2,16}(?:[A-Z][a-z]{2,16})?\b/g)].filter(m=>!BADN.has(m[0])).map(m=>({v:m[0],at:m.index,num:false}));
 for(const r of s.matchAll(/\b\d+(?:[.,]\d+)?(?: *[%]| +(?:kg|grams?|g|km|meters?|m|gbp|usd|eur|units))?(?=$|[^A-Za-z0-9])/gi)){
  if(a.some(e=>e.at===r.index))continue;a.push({v:r[0],at:r.index,num:true});
 }
 return a.sort((a,b)=>a.at-b.at);
}
function mask(s,es){
 let out='',p=0;
 for(let i=0;i<es.length;i++){const x=es[i];out+=s.slice(p,x.at)+(i===0?'<x>':'<y>');p=x.at+x.v.length;}
 return out+s.slice(p);
}
function parseQuestion(q,m,resolver=choose){
 const a=q.trim().replace(/\?$/,'').replace(/^(?:what|who|where|which(?: person| place| company)?)\s+(?:is|was|are|were)\s+/i,'');
 const pieces=a.split(/\s+of\s+/i).map(x=>x.replace(/^the\s+/i,'').trim());
 const ent=pieces.pop();
 if(!/^[A-Z][A-Za-z]{2,24}$/.test(ent)||pieces.length<1||pieces.length>5)return null;
 const ops=pieces.reverse().map(p=>resolver(m.query,p));
 return ops.every(Boolean)?{ent,ops}:null;
}
function parse(text,m){
 const edges=new Map();
 const add=(a,kind,d,b,source)=>{
  const k=a.toLowerCase()+'\0'+kind+'\0'+d;
  if(!edges.has(k))edges.set(k,new Map());
  edges.get(k).set(b.toLowerCase(),{v:b,source});
 };
 for(const s of text.split(/(?<=[.!?])\s+|\n+/).map(s=>s.trim()).filter(Boolean)){
  if(/\b(?:not|never|might|maybe|possibly|allegedly|if)\b/i.test(s))continue;
  const es=entities(s);if(es.length!==2||es[0].v===es[1].v)continue;
  const masked=mask(s,es);const k=choose(m.family,masked);if(!k||!m.role[k])continue;
  const dir=choose(m.role[k],masked);if(!dir)continue;
  const a=es[dir==='F'?0:1],b=es[dir==='F'?1:0];if(a.num)continue;
  add(a.v,k,'F',b.v,s);if(!b.num)add(b.v,k,'I',a.v,s);
 }
 return edges;
}
function solve(text,q,m,limits=5,resolver=choose){
 if(text.length>262144||q.length>1024)return null;
 const parsed=parseQuestion(q,m,resolver);if(!parsed||parsed.ops.length>limits)return null;
 const edges=parse(text,m);let a=parsed.ent;
 const evidence=[];for(const op of parsed.ops){
  const [k,d]=op.split(':');const e=edges.get(a.toLowerCase()+'\0'+k+'\0'+d);if(!e||e.size!==1)return null;
  const r=e.values().next().value;evidence.push({from:a,relation:k,direction:d,to:r.v,source:r.source});a=r.v;
 }
 return {value:a,evidence};
}
const api={train,feats,choose,entities,mask,parseQuestion,parse,solve};
if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.CountsRelations=api;
})(globalThis);

