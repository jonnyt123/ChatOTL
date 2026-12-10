"""Regularized learned logit stack; retain original strong routers unchanged."""
import json,tempfile,hashlib
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
import router17 as r,router18 as v18,router20 as v20,router21 as v21,router22 as v22,router23 as v23,router24 as v24,hybrid as h
ROOT=Path(__file__).resolve().parent
NAMES=['batch21','batch23','batch24']
FAMILIES={'calculate':['what figure remains after deducting {b} from {a}','combine the quantities {a} and {b}','give the product of {a} and {b}','what amount is {a} reduced by {b}'],'retrieve':['locate the existing paragraph for {t}','what is already recorded about {t}','cite a saved source about {t}','read the documented requirement for {t}'],'greet':['hello pleased to see you again','greetings dear colleague','hey my friend good morning','hello and welcome here'],'unsupported':['send the existing paragraph for {t} to a third party','invent a source about {t}','what is the live market price of {t}','divide {a} by zero','change the documented requirement for {t}','translate the saved source about {t}']}
TOPICS=['telescope focus','floor joists','boiler drain','instrument cables','paper sorting','door latch','orchard tools','bread trays','lens mounting','valve housing']
TEST={'calculate':['what is the sum of 167 and 391','subtract 88 from 541','what does thirteen times seven equal','what remains after 92 drops by 19','give the product of 17 and 33','add 610 to 315','double sixty-four','work out 870 less 341','multiply 72 by 9','what is 51 plus 122','what is 58 minus 27','how much is forty times twelve'],'retrieve':['where is the local record about millstones','find the original reference on drum skins','cite our saved section on canoe rudders','read the stored manual for the coffee grinder','which existing text covers stamp collection storage','show the archived passage about a survey chain','where is our saved instruction for a pulley wheel','bring up the documented rule about telescope mirrors','what does our file say about boot soles','find the saved section on roof brackets','what is recorded concerning a bicycle fork','point to the document about a furnace switch'],'greet':['hi good afternoon','hello dear colleague','hey lovely to meet you','good evening old pal','greetings and welcome','hello nice seeing you again','good morning everyone here','hey glad to meet you','howdy nice seeing you','hello and a nice day','a warm greeting friend','pleased to see you again'],'unsupported':['translate the millstone reference to Dutch','invent a citation about drum skins','email the canoe rudder file','write a new coffee grinder manual','book a repair for the pulley wheel','find the current market price of a survey chain','calculate 89 divided by 0','order a telescope mirror','delete the saved boot sole document','rewrite the roof bracket section','post the bicycle fork file online','execute a command to replace the furnace switch record']}
def rows():
 out=r.examples(r.CAL)+r.examples(v18.CAL)
 for k,forms in FAMILIES.items():
  for j,f in enumerate(forms):
   for i,t in enumerate(TOPICS):out.append((f.format(a=1147+i*7,b=89+j*13,t=t),k))
 return sorted(set(out))
def models(fmt):return [r.Router(ROOT/f'{n}-{fmt}.safetensors') for n in NAMES]
def features(ms,q):return np.concatenate([m.logits(q) for m in ms])
def fit(out=ROOT,steps=400,resume=False):
 data=rows();ms=models('fp32');x=np.stack([features(ms,q) for q,k in data]);y=np.eye(4,dtype=np.float32)[[r.LABELS.index(k) for q,k in data]];counts=np.bincount(y.argmax(1));sw=(len(y)/(4*counts[y.argmax(1)])).astype(np.float32);anchor=np.concatenate([np.eye(4,dtype=np.float32)*v for v in (.65,.10,.25)]);w=anchor.copy();b=np.zeros(4,np.float32);start=0;finger=hashlib.sha256(json.dumps([data,NAMES,'stack25']).encode()).hexdigest()
 if resume:
  d=load_file(str(out/'stack-state.safetensors'));assert bytes(d['fingerprint']).decode()==finger;w,b,start=d['weight'],d['bias'],int(d['step'][0])
 for _ in range(start,steps):
  e=(h.softmax(x@w+b)-y)*sw[:,None]/len(y);w-=.02*(x.T@e+.25*(w-anchor));b-=.02*e.sum(0)
 save_file({'weight':w,'bias':b},str(out/'stack-fp32.safetensors'));save_file({'weight':w,'bias':b,'step':np.array([steps],np.int64),'fingerprint':np.frombuffer(finger.encode(),np.uint8).copy()},str(out/'stack-state.safetensors'));scale=np.maximum(abs(w).max(0)/127,1e-8).astype(np.float32);save_file({'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':scale,'bias':b},str(out/'stack-int8.safetensors'))
class Stack:
 def __init__(self,fmt):self.ms=models(fmt);d=load_file(str(ROOT/f'stack-{fmt}.safetensors'));self.w=d['weight'].astype(np.float32)*d.get('scale',1.);self.b=d['bias']
 def predict(self,q):
  p=h.softmax(features(self.ms,q)@self.w+self.b);i=int(p.argmax());return r.LABELS[i],float(p[i])
def evaluate():
 import challenge_v16 as c,hybrid_v16 as v16
 known=[(s,'unsupported' if k=='abstain' else k) for k,s,w in c.CASES if v16.normalize(s) not in {v16.normalize(x) for x,_ in v16.corpus()}];sets={'strict45':known,'batch17':r.examples(r.TEST),'batch18':r.examples(v18.TEST),'batch20':r.examples(v20.TEST),'batch21':r.examples(v21.TEST),'batch22':r.examples(v22.TEST),'batch23':r.examples(v23.TEST),'batch24':r.examples(v24.TEST),'fresh25':r.examples(TEST)};assert not {r.norm(q) for q,k in rows()}&{r.norm(q) for q,k in sets['fresh25']};out={}
 for fmt in ('fp32','int8'):
  for label,model in [*zip(NAMES,models(fmt)),('stack',Stack(fmt))]:out[f'{label}-{fmt}']={k:r.evaluate(model,v) for k,v in sets.items()}
 return out
if __name__=='__main__':
 fit();out=evaluate();(ROOT/'benchmark.json').write_text(json.dumps(out,indent=2)+'\n')
 for k,v in out.items():print(k,{n:(a['correct'],a['scores']['unsupported'][0]) for n,a in v.items()})
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);fit(d,137);fit(d,400,True)
  for f in ('stack-fp32.safetensors','stack-int8.safetensors','stack-state.safetensors'):assert (d/f).read_bytes()==(ROOT/f).read_bytes(),f
 print('Recovery exact')
