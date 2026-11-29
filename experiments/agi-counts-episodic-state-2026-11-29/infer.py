"""Inference only: public JSON episode protocol, no deserialization of Python objects."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from core import N,Core,text_features
m=Core()
with np.load(Path(__file__).with_name('episodic-checkpoint.npz'),allow_pickle=False) as z:
 m.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files},strict=True)
m.eval()
def answer(record):
 events=record['events'];cues=record['read_cues'];u=record['subject']
 if not 1<=len(events)<=256 or not 1<=len(cues)<=2:return None
 names=list(dict.fromkeys([u]+[n for _,a,b in events for n in (a,b)]))
 if len(names)>N:return None
 cues=cues if len(cues)==2 else cues+['use this result']
 t=torch.tensor(np.array([[text_features(s) for s,_,_ in events]]))
 e=torch.tensor([[[names.index(a),names.index(b)] for _,a,b in events]])
 q=torch.tensor(np.array([[text_features(s) for s in cues]]))
 with torch.no_grad():
  p,*_=m(t,e,q,torch.tensor([[names.index(u)]]))
 i=int(p[0].argmax())
 return names[i] if i<len(names) else None
if __name__=='__main__':print(json.dumps({'answer':answer(json.load(sys.stdin))}))
