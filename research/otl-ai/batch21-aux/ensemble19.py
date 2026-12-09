"""Calibrated learned linear stacking of preserved 17/18 routers; research only."""
import json
from pathlib import Path
import numpy as np
import router17 as r,router18 as v,hybrid as h,hybrid_v16 as v16,challenge_v16 as c
ROOT=Path(__file__).parent
from safetensors.numpy import save_file,load_file
# Fit stacking only on the two historical calibration sets (never final test sets).
def rows():
 return sorted(set(r.examples(r.CAL)+r.examples(v.CAL)))
def get_models(fmt):return [r.Router(ROOT/f'batch{n}-{fmt}.safetensors') for n in (17,18)]
def features(models,s):return np.concatenate([m.logits(s) for m in models])
def fit():
 x=np.stack([features(get_models('fp32'),s) for s,k in rows()]);y=np.eye(4,dtype=np.float32)[[r.LABELS.index(k) for s,k in rows()]];w=np.concatenate([np.eye(4,dtype=np.float32)*.5]*2);b=np.zeros(4,np.float32)
 for _ in range(200):
  e=(h.softmax(x@w+b)-y)/len(y);w-=.025*(x.T@e+.1*(w-np.concatenate([np.eye(4,dtype=np.float32)*.5]*2)));b-=.025*e.sum(0)
 save_file({'weight':w,'bias':b},str(ROOT/'stack-fp32.safetensors'));scale=np.maximum(abs(w).max(0)/127,1e-8).astype(np.float32);save_file({'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':scale,'bias':b},str(ROOT/'stack-int8.safetensors'))
class Stack:
 def __init__(self,fmt):
  self.models=get_models(fmt);d=load_file(str(ROOT/f'stack-{fmt}.safetensors'));self.w=d['weight'].astype(np.float32);self.b=d['bias'];self.w*=d.get('scale',1.)
 def predict(self,s):
  p=h.softmax(features(self.models,s)@self.w+self.b);i=int(p.argmax());return r.LABELS[i],float(p[i])
def evaluate():
 known=[(s,'unsupported' if k=='abstain' else k) for k,s,w in c.CASES if v16.normalize(s) not in {v16.normalize(x) for x,_ in v16.corpus()}];sets={'prior45':known,'prior48':r.examples(r.TEST),'fresh48':r.examples(v.TEST)};out={}
 for fmt in ['fp32','int8']:
  for name,m in [('17',get_models(fmt)[0]),('18',get_models(fmt)[1]),('stack',Stack(fmt))]:
   out[f'{name}-{fmt}']={k:r.evaluate(m,rs) for k,rs in sets.items()}
 return out
if __name__=='__main__':fit();(ROOT/'stack-benchmark.json').write_text(json.dumps(evaluate(),indent=2)+'\n')
