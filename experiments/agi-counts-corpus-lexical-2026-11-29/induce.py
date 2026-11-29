import collections as c,json,math,re
from pathlib import Path
query={'maker:F':['maker','manufacturer','builder','creator','assembler'],'maker:I':['product','creation','device built'],'owner:F':['owner','holder','possessor'],'owner:I':['property','asset','possession'],'parent:F':['parent','father','guardian'],'parent:I':['child','offspring','heir'],'base:F':['base','headquarters','location'],'base:I':['tenant','resident','hosted organization'],'mentor:F':['mentor','teacher','trainer'],'mentor:I':['student','pupil','trainee'],'carrier:F':['carrier','courier','transporter'],'carrier:I':['parcel','shipment','load'],'price:F':['price','cost','listed amount'],'price:I':['priced item']}
refs={k:list(dict.fromkeys(s.split()[-1] for s in v)) for k,v in query.items()}
raw={}
with open('context.tsv') as fin:
 header=next(fin).split(); W=int(header[1]); assert int(header[2])==4615964021
 for l in fin:
  z=l.rstrip('\n').split('\t');f=z[0]
  if f=='W':w=z[1];raw[w]=(int(z[2]),{}, {})
  elif f=='C':
   a,n,g=map(int,z[1:]);raw[w][1][a]=(n,g)
  elif f=='J':raw[w][2][z[1]]=int(z[2])
def build(r):
 n,feats,_=r
 if not n:return {}
 y={}
 for k,(obs,globalct) in feats.items():
  z=math.log((obs+.1)*W/(max(1,n)*8*max(globalct,1)))
  if z>0:y[k]=math.sqrt(z)*math.sqrt(obs/(obs+5))
 y=dict(sorted(y.items(),key=lambda x:x[1],reverse=True)[:5000])
 e=math.sqrt(sum(v*v for v in y.values()))
 return {k:v/e for k,v in y.items()} if e else {}
vec={k:build(a) for k,a in raw.items()}
def similarity(a,b):
 x,y=vec.get(a,{}),vec.get(b,{})
 if len(x)>len(y):x,y=y,x
 sim=sum(v*y.get(k,0) for k,v in x.items())
 o=raw[a][2].get(b,0);e=8*raw[a][0]*raw[b][0]/W
 return sim/(1+.07*max(0,math.log((o+1)/(e+1))))
def similarities(a):
 if a not in raw or raw[a][0]<10:return []
 out=[]
 for label,r in refs.items():
  picks=sorted([(similarity(a,b),b) for b in r if b!=a and b in raw],reverse=True)
  if picks:out.append((picks[0][0],label,picks[0][1]))
 return sorted(out,reverse=True)
evals=[]
for label,words in refs.items():
 for w in words:
  q=similarities(w)
  if len(q)>1 and sum(b!=w for b in words):
   evals.append((w,q[0][1]==label,q[0][0],q[0][0]-q[1][0]))
best=(0,0,0,(1.,1.)); attempts=[]
for minsim in [.08,.12,.16,.20,.24,.28,.32,.36,.40,.45,.50,.55,.60,.65]:
 for margin in [.02,.035,.05,.075,.10,.12,.15]:
  keep=[z for z in evals if z[2]>=minsim and z[3]>=margin]
  good=sum(x[1] for x in keep);bad=len(keep)-good
  if good and good/len(keep)>=.85:
   if (good,-bad,-(minsim+margin))>best[:3]:best=(good,-bad,-(minsim+margin),(minsim,margin))
cells={}
for a in raw:
 s=similarities(a);cut,gap=best[3]
 sel=s[0] if len(s)>1 and s[0][0]>=cut and s[0][0]-s[1][0]>=gap else None
 cells[a]={'frequency':raw[a][0],'match':sel,'top':s[:3]}
d={'scanned_words':W,'training_labels':len(refs),'threshold':best[3],'calib_correct':best[0],'calib_wrong':-best[1],'calib_total':len(evals),'refs':refs,'cells':cells}
Path('distribution.json').write_text(json.dumps(d,separators=(',',':')))
for w in 'fabricator proprietor progenitor home city instructor shipper constructor tutor educator lecturer ancestor custodian artisan producer zxqvorn'.split(): print(w,cells[w])
print('calibration',best,len(evals))
