"""Trainable lexical Count heads and recurrent episodic tensor; no transcript retrieval."""
import math,re,json,random,hashlib,time,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(841);torch.set_num_threads(3)
TH=4;N=12;E=10;SIZE=384
TRAIN=[['{x} owns {y}','{y} belongs to {x}','{x} is the owner of {y}'],['{x} knows {y}','{y} is known by {x}','{x} got to know {y}'],['{x} works at {y}','{y} employs {x}','{x} does work at {y}'],['{x} carries {y}','{y} is carried by {x}','{x} is holding {y}']]
KEYS=[['owner asset','owned property','owns'],['known person','acquaintance','knows'],['workplace','works at','employment'],['carried thing','carries','holding']]
VECTOR_WORDS=re.compile(r'[a-z]+|\[[xy]\]')
def text_features(text):
 w=VECTOR_WORDS.findall(text.lower()); out=np.zeros(SIZE,dtype=np.float32)
 def f(t):
  i=int(hashlib.blake2s(t.encode(),digest_size=4).hexdigest(),16)%SIZE;out[i]+=1
 for i,x in enumerate(w):
  f('u:'+x)
  if i:f('p:'+w[i-1]+' '+x)
  if i>1:f('q:'+w[i-2]+' '+x)
 return out
def evfmt(rel,reverse,phase,rng):
 assert phase=='train'
 l=TRAIN[rel]
 if reverse:return l[1].format(x='[y]',y='[x]')
 return rng.choice(l[::2]).format(x='[x]',y='[y]')
def qfmt(h,phase,rng):
 assert phase=='train'
 f=KEYS
 key=rng.choice(f[h]) if h<TH else ('use this result' if phase=='train' else 'give this result')
 return text_features(key)
def dataset(n,seed,phase):
 rng=random.Random(seed);all=[]
 for i in range(n):
  case=['direct','newest','two-hop','late-correction','missing','unrelated'][i%6]
  if phase=='train':r,s=rng.choice([(x,(x+1)%TH) for x in range(TH)]+[(x,x) for x in range(TH)])
  else:r,s=rng.choice([(x,(x+2)%TH) for x in range(TH)]+[(x,(x+3)%TH) for x in range(TH)])
  # Novel vertex IDs are independently permuted for each dialogue.
  u,v,w,old,alt,d1,d2,d3,d4,d5,d6,d7=rng.sample(range(N),N)
  used=set()
  def pack(a,k,b):
   rev=rng.randrange(2);t=text_features(evfmt(k,rev,phase,rng))
   return [t,b if rev else a,a if rev else b,k,rev]
  tr=[];answer=N
  h=r
  if case in ('direct','newest'):
   k=TH;answer=v
   if case=='newest':tr.append((u,r,old))
   tr.append((u,r,v))
  elif case in ('two-hop','late-correction'):
   k=s;answer=w
   if case=='late-correction':tr.extend([(u,r,old),(old,s,alt)])
   tr.extend([(u,r,v),(v,s,w)])
  elif case=='missing':
   k=s;ifb=rng.randrange(2)
   tr.append((u,r,v) if ifb else (v,s,w))
  else:
   k=TH
   tr.extend([(v,r,w),(u,(r+1)%TH,old)])
  full=[]
  for a,j,b in tr:
   full.extend(rng.sample([(d1,k%TH,d2),(d3,k%TH,d4),(d5,k%TH,d6),(d6,k%TH,d7)],rng.randrange(2)))
   full.append((a,j,b))
  while len(full)<E:
   p=rng.randrange(len(full)+1)
   full.insert(p,(rng.choice((d1,d2,d3,d4,d5,d6,d7)),rng.randrange(TH),rng.choice((d1,d2,d3,d4,d5,d6,d7))))
  ev=[pack(*j) for j in full]
  eo=np.array([qfmt(h,phase,rng),qfmt(k,phase,rng)])
  all.append((ev,eo,u,h,k,answer,case))
 feats=torch.tensor(np.array([[r[0] for r in row[0]] for row in all]))
 buf=torch.tensor(np.array([[r[1:] for r in row[0]] for row in all]))
 asks=torch.tensor(np.array([r[1] for r in all]))
 rest=torch.tensor(np.array([r[2:6] for r in all]))
 return (feats,buf,asks,rest,[r[6] for r in all])
class Core(nn.Module):
 def __init__(self):
  super().__init__()
  self.write=nn.Linear(SIZE,TH)
  self.dir=nn.Linear(SIZE,2)
  self.read=nn.Linear(SIZE,TH+1)
  self.forget=nn.Parameter(torch.tensor(0.9))
 def forward(self,t,e,q,r,ab='none'):
  wf=self.write(t);df=self.dir(t);rf=self.read(q)
  cw=wf.softmax(-1);di=df.softmax(-1);rr=rf.softmax(-1);b=t.shape[0]
  x=F.one_hot(e[:,:,0],N).float();y=F.one_hot(e[:,:,1],N).float()
  u=(x[:,:,:,None]*y[:,:,None,:])*di[:,:,0,None,None]+(y[:,:,:,None]*x[:,:,None,:])*di[:,:,1,None,None]
  m=torch.zeros(b,TH,N,N)
  g=self.forget.sigmoid() if ab!='no_overwrite' else 0
  for i in range(t.size(1)):
   delta=cw[:,i,:,None,None]*u[:,i,None,:,:]
   m=m*(1-g*delta.sum(-1,keepdim=True))+delta
  if ab=='no_state':m=m*0
  m=m/m.sum(-1,keepdim=True).clamp_min(1)
  eye=torch.eye(N).expand(b,1,N,N)
  m=torch.cat((m,eye),1)
  p=F.one_hot(r[:,0],N).float()
  for i in range(1 if ab=='one_hop' else 2):
   step=(rr[:,i,:,None,None]*m).sum(1)
   p=torch.bmm(p[:,None,:],step).squeeze(1)
  no=(1-p.sum(-1,keepdim=True)).clamp_min(0)
  return torch.cat((p,no),1),wf,df,rf
def evaluate(net,data):
 x,e,q,r,case=data;out={}
 with torch.no_grad():
  for a in ('none','no_state','no_overwrite','one_hop'):
   p,*_=net(x,e,q,r,a)
   t=p.argmax(-1);true=r[:,-1];out[a]={}
   for c in sorted(set(case)):
    mask=torch.tensor([z==c for z in case]);out[a][c]={'exact':int((t[mask]==true[mask]).sum()),'total':int(mask.sum()),'wrong_emitted':int(((t!=true)&(t!=N)&mask).sum())}
 return out
def main():
 start=time.monotonic();train=dataset(2304,12081,'train')
 net=Core();opt=torch.optim.AdamW(net.parameters(),lr=.025)
 x,e,q,r,_=train
 for epoch in range(13):
  for z in torch.randperm(len(x)).split(72):
   a,bb,cc,rr=x[z],e[z],q[z],r[z]
   p,w,d,h=net(a,bb,cc,rr)
   loss=F.nll_loss(p.clamp_min(1e-7).log(),rr[:,-1])+0.42*(
    F.cross_entropy(w.flatten(0,1),bb[:,:,2].flatten())+F.cross_entropy(d.flatten(0,1),bb[:,:,3].flatten())
    +F.cross_entropy(h.flatten(0,1),rr[:,1:3].flatten()))
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if epoch%4==3:print('epoch',epoch+1,round(float(loss.detach()),3),flush=True)
 # State is newly created for every independent episode. The inference core never sees edge labels.
 v=evaluate(net,train)
 report={'train_dialogues':len(train[-1]),'synthetic_training_only':True,'update_gate':float(net.forget.detach().sigmoid()),'metrics':v,'elapsed_s':round(time.monotonic()-start,2)}
 Path('new-training-fit-report.json').write_text(json.dumps(report,indent=2))
 np.savez_compressed('new-episodic-checkpoint.npz',**{k:v.detach().numpy() for k,v in net.state_dict().items()})
 print(json.dumps(report),flush=True)
if __name__=='__main__':main()
