'use strict';
const C=require('./relations.js');
function makeResolver(checkpoint, {forceLexicalEvidence=false}={}) {
 return (m,phrase) => {
  const normal=C.choose(m,phrase);
  const content=C.feats(phrase,m.kind).filter(([k])=>k.startsWith('w:')||k.startsWith('s:'));
  if(normal&&(!forceLexicalEvidence||content.some(([k])=>Object.hasOwn(m.learnedVocab,k)))) return normal;
  const x=phrase.toLowerCase().trim();
  if(!/^[a-z]+$/.test(x)||!Object.hasOwn(checkpoint.lookup,x))return null;
  const entry=checkpoint.lookup[x];
  return entry?.[0]>0&&Object.hasOwn(m.w,entry[1])?entry[1]:null;
 };
}
module.exports={makeResolver};
