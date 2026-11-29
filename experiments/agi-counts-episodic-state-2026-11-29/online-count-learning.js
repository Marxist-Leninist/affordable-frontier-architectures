(function(root){
'use strict';
const LEX=s=>s.toLowerCase().match(/[\p{L}\p{N}]+(?:['’\-][\p{L}\p{N}]+)*/gu)||[];
const STOP=new Set('i me you your a an the is are was were what when where which who how why does do did have had tell about can could explain define know please meaning of in on write learned learn source search someone information plain english simple words briefly short'.split(' '));
const role=q=>/^(when|what year|in what year)/i.test(q.trim())?'time':/^(who|by whom)/i.test(q.trim())?'person':/^(where|in which (?:country|city))/i.test(q.trim())?'place':'other';
function stem(w){if(w.endsWith('ies')&&w.length>5)return w.slice(0,-3)+'y';if(w.endsWith('s')&&!w.endsWith('ss')&&w.length>4)return w.slice(0,-1);return w;}
function hash(s){let h=2166136261;for(let i=0;i<s.length;i++)h=Math.imul(h^s.charCodeAt(i),16777619);return (h>>>0)%65521;}
function id(s,q){return hash(role(q)+'\u0000'+s);}
function features(q,alias=''){
 const w=LEX(q).filter(x=>!STOP.has(x)).map(stem),a=LEX(alias).filter(x=>!STOP.has(x)).map(stem);
 let out=new Map();
 for(const x of w.concat(a).slice(0,20)){if(x.length>2){out.set(id(x,q),1);}}
 for(const x of w.slice(1).map((x,i)=>w[i]+':'+x).concat(a.slice(1).map((x,i)=>a[i]+':'+x)).slice(0,25)){out.set(id(x,q),.42);}
 return out;
}
function model(){return {schema:'counts.online.ngram.1',num:0,rows:Object.create(null),vocab:[]};}
function suffix(z,k){return k?z.slice(-k).join(','):'';}
function teach(m,q,text,alias=''){
 if(m.num>=128||q.length>240||text.length>600)return false;
 const f=features(q,alias), ws=LEX(text).slice(0,21);
 if(!f.size||ws.length<3)return false;
 const ix=new Map(m.vocab.map((w,i)=>[w,i]));const z=ws.map(x=>{if(ix.has(x))return ix.get(x);const n=m.vocab.length;m.vocab.push(x);ix.set(x,n);return n;});z.push(-1);
 for(const [j,w] of f){
  const table=m.rows[j]??=(Object.create(null));
  const h=[];
  for(let i=0;i<z.length;i++){
   const t=z[i];
   for(let k=0;k<=Math.min(4,i);k++){
    const key=i===0?'START':suffix(h,k);
    const dist=table[key]??=(Object.create(null));
    dist[t]=(dist[t]||0)+w;
   }
   h.push(t);
  }
 }
 m.num++;return true;
}
function ask(m,q){
 if(!m.num||q.length>240||!/^(?:what|when|where|who|which|define|explain|tell me)/i.test(q.trim()))return null;
 const f=features(q), available=[...f].filter(([i])=>Object.hasOwn(m.rows,i));
 const total=[...f.values()].reduce((x,y)=>x+y,0),hit=available.reduce((x,[,w])=>x+w,0);
 if(!available.length||hit<1||hit/Math.max(1,total)<.45)return null;
 const h=[];let margin=1;
 for(let t=0;t<22;t++){
  const sum=new Map();
  for(const [i,w] of available){
   const tab=m.rows[i];
   let a;for(let k=Math.min(h.length,4);k>=0;k--){a=tab[t===0?'START':suffix(h,k)];if(a)break;}
   if(!a)continue;
   const n=Object.values(a).reduce((x,y)=>x+y,0);
   for(const [k,v] of Object.entries(a))sum.set(+k,(sum.get(+k)||0)+w*v/n);
  }
  const p=[...sum].sort((a,b)=>b[1]-a[1]||a[0]-b[0]);
  if(!p.length)return null;
  margin=Math.min(margin,(p[0][1]-(p[1]?.[1]||0))/hit);
  if(p[0][0]===-1)break;
  h.push(p[0][0]);
 }
 if(h.length<3||margin<.18)return null;
 const value=h.map(x=>m.vocab[x]).join(' ');return {value:value[0].toUpperCase()+value.slice(1)+'.',strength:margin};
}
const P={model,teach,ask};
if(typeof module!=='undefined'&&module.exports)module.exports=P;else root.CountsLearn=P;
})(globalThis);
