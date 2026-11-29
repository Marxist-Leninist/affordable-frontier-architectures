'use strict';
const fs=require('node:fs'), rel=require('./relations'), bind=require('./binding');
const {makeResolver}=require('./lexical');
const resolver=makeResolver(require('./lexical-checkpoint.json'),{forceLexicalEvidence:true});
const [mode,arg,...rest]=process.argv.slice(2);
if(mode==='ask'&&arg&&rest.length){
 console.log(JSON.stringify(rel.solve(fs.readFileSync(arg,'utf8'),rest.join(' '),require('./relation-model.json'),5,resolver)));
}else if(mode==='bind'&&arg){
 const model=require('./bind-model.json');
 console.log(JSON.stringify(bind.bind([arg,...rest].join(' '),model,rel)));
}else{
 console.error('Usage: node infer.cjs ask passage.txt "Who is the instructor of Laren?"');
 process.exitCode=2;
}
