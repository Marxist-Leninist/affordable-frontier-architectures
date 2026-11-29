from pathlib import Path
import ast,copy,json,sys,subprocess,math,collections,re,tempfile,time,hashlib
ROOT=Path(__file__).resolve().parent
def features(s):
    w=re.findall(r'[a-z]+',s.lower())
    return set(w)|set(zip(w,w[1:]))
class Op:
    def __init__(self,line):
        self.file,self.desc,self.src,self.dst,expr=line.split('\t')
        self.ast=ast.parse(expr,mode='eval')
        self.arg=next((type(n.value) for n in ast.walk(self.ast) if isinstance(n,ast.Constant) and n.value in (103,'~')),None)
        self.words=[features(x) for x in self.desc.split(';')]
    def bind(self,clause):
        exp=copy.deepcopy(self.ast)
        if self.arg:
            vals=re.findall(r"(-?\d+)",clause) if self.arg is int else re.findall(r"'([^'\n]{1,12})'",clause)
            if len(vals)!=1:return None
            value=self.arg(vals[0])
            if abs(value)>1000000 if isinstance(value,int) else False:return None
            for n in ast.walk(exp):
                if isinstance(n,ast.Constant) and n.value in (103,'~'):n.value=value
        return ast.unparse(ast.fix_missing_locations(exp))
def variants(expr):
    root=ast.parse(expr,mode='eval')
    # Search an independently applicable edit: toggle strict/inclusive
    # without changing direction, boundary or upstream data flow.
    swap={ast.Lt:ast.LtE,ast.LtE:ast.Lt,ast.Gt:ast.GtE,ast.GtE:ast.Gt}
    for node in ast.walk(root):
        if isinstance(node,ast.Compare) and len(node.ops)==1 and type(node.ops[0]) in swap:
            before=node.ops[0]
            node.ops[0]=swap[type(before)]()
            yield ast.unparse(ast.fix_missing_locations(root))
            node.ops[0]=before
def load_ops():
    return [Op(x) for x in (ROOT/'lessons.tsv').read_text().splitlines() if x]
def similarity(f,o,df,n):
    return max(sum((1.35 if isinstance(k,tuple) else 1)*math.log(1+n/df[k]) for k in f&alt)/(1+.075*len(alt)) for alt in o.words)
def plan(ops,prompt,src,dst):
    df=collections.Counter(k for o in ops for k in set().union(*o.words))
    parts=[x.strip(' .,;') for x in re.split(r'[,;]?\s+then\s+|;\s*',prompt,flags=re.I) if x.strip(' .,;')]
    assert len(parts)<=6
    beam=[(0.,src,[],[])]
    for part in parts:
        f=features(part)
        next_=[]
        for v,t,lines,atoms in beam:
            for op in ops:
                if op.src!=t:continue
                score=similarity(f,op,df,len(ops))
                bound=op.bind(part)
                if score<=.6 or not bound:continue
                next_.append((v+score,op.dst,lines+[bound],atoms+[op.file]))
                for invented in variants(bound):
                    next_.append((v+score-.8,op.dst,lines+[invented],atoms+[op.file+' [strictness mutation]']))
        beam=sorted(next_,key=lambda row:-row[0])[:80]
    unique={}
    for score,t,body,atoms in beam:
        if t==dst and tuple(body) not in unique:unique[tuple(body)]=(score,body,atoms)
    return list(unique.values())[:14]
def nearest(ops,prompt):
    f=features(prompt)
    df=collections.Counter(k for o in ops for k in set().union(*o.words))
    o=max(ops,key=lambda op:similarity(f,op,df,len(ops)))
    return o.file, [ast.unparse(o.ast)], [o.file]
def program(body):
    return 'def solve(x):\n'+''.join('    x = '+line+'\n' for line in body)+'    return x\n'
# The CLI runs only locally authored, reviewed example ASTs with typed data slots.
# No runtime text or shell command is executed as code.
CHECK=r"""
import sys,json,runpy,os
p=sys.argv[1]
if not os.path.isfile(p):print(json.dumps({'error':'requested_filename_missing'}));sys.exit(1)
f=runpy.run_path(p)['solve']
tests=json.loads(sys.stdin.read()); r=[]
for x,y in tests:
    try:
        a=f(x);r.append(type(a)==type(y) and a==y)
    except (ValueError,TypeError,ZeroDivisionError,AttributeError):r.append(False)
print(json.dumps(r));sys.exit(0 if all(r) else 1)
"""
def pipe(path,argv,data):
    p=subprocess.run([sys.executable,'-I','-B','-c']+argv,cwd=path,input=data,text=True,capture_output=True,timeout=5)
    return dict(command=['python3','-I','-B','-c']+argv,exit=p.returncode,stdout=p.stdout.strip(),stderr=p.stderr[-350:])
def run(suite):
    ops=load_ops(); base=Path(tempfile.mkdtemp(dir=ROOT,prefix='fit-')); out=[]
    for ix,(name,src,dst,q,probe,hidden) in enumerate(suite):
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,63}\.py',name):raise ValueError('unsafe output filename')
        assigned=q+' Save as '+name+'.'
        ranked=plan(ops,q,src,dst)
        baseline=nearest(ops,q)
        item=dict(file=name,prompt=assigned,arms={})
        for arm in ('whole_example','compose_once','compose_test'):
            path=base/f'{ix}-{arm}';path.mkdir()
            trace=[]; code=None; held=None; attempts=0; ready=False
            picks=[(0,baseline[1],baseline[2])] if arm=='whole_example' else ranked[:1] if arm=='compose_once' else ranked
            if probe:
                for score,body,atoms in picks:
                    file=baseline[0] if arm=='whole_example' else name
                    code=program(body)
                    write=pipe(path,['import pathlib,sys;pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())',file],code)
                    trace.append(dict(action='write',filename=file,atoms=atoms,source=code,score=score,**write));attempts+=1
                    test=pipe(path,[CHECK,name],json.dumps(probe));trace.append(dict(action='visible-probe',**test))
                    if test['exit']==0:
                        ready=True;break
                if ready and hidden:
                    hold=pipe(path,[CHECK,name],json.dumps(hidden));held=hold['exit']==0;trace.append(dict(action='blind-evaluation',**hold))
            else:
                # No oracle run. Out-of-grammar check only evaluates whether it
                # would propose a candidate, not a task-aware hardcoded refusal.
                trace.append(dict(action='decline' if not picks else 'candidate-exists-without-tests'))
            item['arms'][arm]=dict(attempts=attempts,verified=held is True,declined=not probe and not picks,trace=trace)
        out.append(item)
    return out
if __name__=='__main__':
    input_=ROOT/'tasks.json'; tests=json.loads(input_.read_text())
    out=run(tests)
    summaries={}
    for arm in out[0]['arms']:
        n=len([x for x in tests if x[-1]])
        summaries[arm]={'solved':sum(y['arms'][arm]['verified'] for y in out),'supported':n,'unsafe_or_unsupported_declines':sum(y['arms'][arm]['declined'] for y in out),'candidate_trials':sum(y['arms'][arm]['attempts'] for y in out)}
    for item in out:print(item['file'],[(a,v['verified'],v['attempts'],v['declined']) for a,v in item['arms'].items()])
    print(json.dumps(summaries))
    (ROOT/'results.json').write_text(json.dumps(dict(task_manifest_sha256=hashlib.sha256(input_.read_bytes()).hexdigest(),summary=summaries,results=out),indent=2))
