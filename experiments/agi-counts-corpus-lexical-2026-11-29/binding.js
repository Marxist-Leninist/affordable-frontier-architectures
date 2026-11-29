(function(root){
'use strict';
const RX=/"[^"\r\n]{1,96}"|'[^'\r\n]{1,96}'|\b[a-zA-Z][A-Za-z0-9_-]{0,62}\.(?:csv|txt|json|py)\b|(?<![\w.])-?\d+(?:\.\d+)?(?!\d|\.\d)/g;
const types={fib:{first:'num',second:'num',n:'num',file:'file'},multiples:{divisor:'num',limit:'num',file:'file'},replace:{old:'str',fresh:'str',file:'file'}};
function values(text){
 const ids={num:0,str:0,file:0};
 return [...text.matchAll(RX)].map(x=>{
  const raw=x[0],at=x.index,type=/^(?:["'])/.test(raw)?'str':/\.(?:csv|txt|json|py)$/.test(raw)?'file':'num';
  return {raw,at,end:at+raw.length,type,index:ids[type]++};
 });
}
const tok=s=>s.toLowerCase().match(/[a-z]+/g)||[];
function normal(text,arr){
 let z='',i=0;for(const a of arr){z+=text.slice(i,a.at)+' '+a.type+'value ';i=a.end;}return z+text.slice(i);
}
function fs(text,arr,target){
 const left=arr.filter(x=>x.end<=target.at).at(-1),right=arr.find(x=>x.at>=target.end);
 const l=tok(text.slice(left?.end??0,target.at).split(/[.;!?]/).at(-1)).slice(-6);
 const r=tok(text.slice(target.end,right?.at??text.length).split(/[.;!?]/)[0]).slice(0,6);
 const out={b:1,['type:'+target.type]:1};
 for(const [side,ws] of [['l',l],['r',r]]){for(let i=0;i<ws.length;i++){
  const word=ws[i],p=side==='l'?ws.length-i:i+1;out[side+'w:'+word]=.38/p;out[side+'w2:'+word]=.15;out['either:'+word]=Math.max(out['either:'+word]||0,1.1/p);
  if(i>0){out[side+'b:'+ws[i-1]+' '+word]=.55/p;out['either-b:'+ws[i-1]+' '+word]=Math.max(out['either-b:'+ws[i-1]+' '+word]||0,1.25/p);}
  const w='^'+word+'$';for(let j=0;j+3<=w.length;j++)out[side+'c:'+w.slice(j,j+3)]=.25/p;
 }}
 out['ord:'+target.index]=.075;
 return Object.entries(out);
}
function get(w,f){return f.reduce((s,[k,v])=>s+(w[k]||0)*v,0);}
function fit(rows,C){
 const tasks=C.train(rows.map(r=>[normal(r.text,values(r.text)),r.task]),'family');
 const learners=Object.fromEntries(Object.entries(types).map(([k,v])=>[k,Object.fromEntries(Object.keys(v).map(s=>[s,{}]))]));
 const train=[];
 for(const r of rows){const arr=values(r.text);
  for(const [slot,ty] of Object.entries(types[r.task])){
   const a=arr.filter(z=>z.type===ty).map(z=>({id:z.index,f:fs(r.text,arr,z),good:z.raw===r.answer[slot]}));
   if(a.some(z=>z.good)&&a.some(z=>!z.good))train.push([learners[r.task][slot],a]);
  }
 }
 for(let ep=0;ep<37;ep++)for(let j=0;j<train.length;j++){
  const [w,a]=train[(j+ep*73)%train.length];
  const k=a.map(s=>({...s,score:get(w,s.f)})).sort((x,y)=>y.score-x.score);
  const p=k.find(z=>z.good),n=k.find(z=>!z.good);if(p.score>=n.score+1.5)continue;
  for(const [f,v] of p.f)w[f]=(w[f]||0)+.32*v;
  for(const [f,v] of n.f)w[f]=(w[f]||0)-.32*v;
 }
 return {tasks,learners};
}
function bind(text,m,C){
 if(text.length>8192)return null;const a=values(text),task=C.choose(m.tasks,normal(text,a));
 if(!task||!types[task])return null;
 const refs={},known=new Set();
 for(const [s,k] of Object.entries(types[task])){
  const w=m.learners[task][s],xs=a.filter(z=>z.type===k).map(z=>({...z,score:get(w,fs(text,a,z))})).sort((a,b)=>b.score-a.score);
  if(!xs.length||xs.length>1&&xs[0].score-xs[1].score<.13)return null;
  const v=xs[0],ptr=v.type+':'+v.index;if(known.has(ptr))return null;
  function cue(x){const last=a.filter(y=>y.end<=x.at).at(-1);return tok(text.slice(last?.end??0,x.at).split(/[.,:;!?]/).at(-1)).slice(-2).join(' ');}
  const ck=cue(v); if(ck && xs.slice(1).some(x=>cue(x)===ck))return null;
  refs[s]={symbol:'COPY_'+v.type.toUpperCase()+'_'+v.index,value:v.raw};known.add(ptr);
 }
 return {task,refs};
}
const api={fit,bind,values,types};
if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.CountsBinding=api;
})(globalThis);

