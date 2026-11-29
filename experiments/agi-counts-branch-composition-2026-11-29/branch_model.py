"""Count-ranked AST productions plus a bounded generic variable graph."""
from collections import Counter
from pathlib import Path
import ast, json, math, re, sys, hashlib
from counts_induce import load_ops, similarity
STOP=set('a an the all each every both of by as from to into and at remaining resulting results items values integers'.split())
def features(s):
 words=re.findall(r'[a-z]+',s.lower())
 residual=[w[:-1] if len(w)>4 and w.endswith('s') else w for w in words if w not in STOP]
 return set(residual)|set(zip(residual,residual[1:]))
# Primitive syntax demonstrations, no end-to-end tasks. Types make an
# operation available without teaching it in combination with any unary op.
DEMO=[
 ("int,int","int","add the results;compute the sum of both;total both sides","a+b"),
 ("int,int","int","subtract the second result from the first;take the difference;first minus second","a-b"),
 ("int,int","int","multiply the two results;take the product;multiply both values","a*b"),
 ("int,int","list[int]","return both numbers as a pair;keep both values together;pair the answers","[a,b]"),
 ("str,str","str","concatenate the results;join the two texts;append the second text","a+b"),
 ("list[int],list[int]","list[int]","append the two lists;combine both lists;concatenate both lists","a+b"),
]
rx=r'[a-z][a-z]{2,15}'
def feature_row(xs):
 return sorted((list(x) if isinstance(x,tuple) else [x] for x in xs))
def unrow(xs):
 return {x[0] if len(x)==1 else tuple(x) for x in xs}
def build_checkpoint():
 return {'schema':'counts-branch-core-v3','lessons_sha256':hashlib.sha256(Path(__file__).with_name('lessons.tsv').read_bytes()).hexdigest(),
         'unary':{o.file:[feature_row(features(x)) for x in o.desc.split(';')] for o in load_ops()},
         'binary':[[feature_row(features(x)) for x in r[2].split(';')] for r in DEMO]}
def train(checkpoint_path=None):
 c=json.loads(Path(checkpoint_path).read_text()) if checkpoint_path else build_checkpoint()
 assert c['schema']=='counts-branch-core-v3' and c['lessons_sha256']==hashlib.sha256(Path(__file__).with_name('lessons.tsv').read_bytes()).hexdigest()
 unary=load_ops()
 for o in unary:o.words=[unrow(x) for x in c['unary'][o.file]]
 binary=[(*r[:2],[unrow(x) for x in z],ast.parse(r[3],mode='eval')) for r,z in zip(DEMO,c['binary'],strict=True)]
 df=Counter(k for o in unary for k in set().union(*o.words))
 db=Counter(k for o in binary for k in set().union(*o[2]))
 return unary,binary,df,db
def binary_score(f,w,db,n):
 return max(sum((1.5 if isinstance(k,tuple) else 1.)*math.log(1+n/db[k]) for k in f&alt)/(1+.075*len(alt)) for alt in w)
class Refs(ast.NodeTransformer):
 def __init__(self,vars):self.vars=vars
 def visit_Name(self,n):
  if isinstance(n.ctx,ast.Load) and n.id in self.vars:return ast.copy_location(ast.Name(id=self.vars[n.id],ctx=ast.Load()),n)
  return n
def rewrite(s,refs):return ast.unparse(ast.fix_missing_locations(Refs(refs).visit(ast.parse(s,mode='eval'))))
def compile_task(letter,typ,m,branch=True):
 unary,binary,df,db=m
 if not letter or len(letter)>2500:return None
 pieces=[x.strip() for x in re.split(r'\s*[;\n]\s*',letter.strip().removesuffix('.'))]
 if len(pieces)>12 or not pieces:return None
 state={'input':('x',typ)}; body=[]; predictions=[];last='input'
 for clause in pieces:
  ret=re.fullmatch(r'return ('+rx+')',clause.lower())
  if ret:
   if clause!=pieces[-1] or ret[1] not in state:return None
   body.append('return '+state[ret[1]][0]); break
  part=re.fullmatch(r'(.+) (?:from|using) ('+rx+r')(?: and ('+rx+r'))? (?:as|into) ('+rx+r')',clause.lower())
  if not part:return None
  optext,src,other,target=part.groups()
  if not branch:src=last
  if src not in state or (other and (other not in state or not branch)) or target in state:return None
  n,t=state[src];gf=features(optext)
  if not other:
   literal=int if re.search(r'(?<![a-z])-?\d+',optext) else (str if re.search(r"'[^']+'",optext) else None)
   options=[(similarity(gf,o,df,len(unary)),o.file,o.dst,o.bind(optext)) for o in unary if t==o.src and o.arg is literal]
   opts=sorted((x for x in options if x[0]>=.9 and x[-1]),reverse=True)
   if not opts or (len(opts)>1 and opts[0][0]-opts[1][0]<.05):return None
   score,tag,out,e=opts[0]; e=rewrite(e,{'x':n})
  else:
   b,t2=state[other]
   cross=sorted([(binary_score(gf,w,db,len(binary)),i,d,tree,s) for i,(s,d,w,tree) in enumerate(binary)],reverse=True)
   opts=[row[:4] for row in cross if row[4]==t+','+t2 and row[0]>=max(.9,cross[0][0]*.68)]
   if not opts or opts[0][0]<.9 or (len(opts)>1 and opts[0][0]-opts[1][0]<.05):return None
   score,tag,out,tree=opts[0]; e=rewrite(ast.unparse(tree),{'a':n,'b':b})
  var='v'+str(len(body)+1);body.append(var+' = '+e);state[target]=(var,out);last=target;predictions.append(tag)
 else:return None
 return 'def solve(x):\n'+''.join('    '+s+'\n' for s in body),predictions
if __name__=='__main__':
 j=json.load(sys.stdin);p=compile_task(j.get('prompt'),j.get('input_type'),train(Path(__file__).with_name('training-checkpoint.json')));print(json.dumps({'code':p[0],'steps':p[1]} if p else None))
