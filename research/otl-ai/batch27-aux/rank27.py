"""Learned rescue probability, calibrated separately from final evaluations."""
import json,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
import rank25 as idx,rank23 as prior,rank24 as p24,scale26 as p26
ROOT=Path(__file__).resolve().parent
s=prior.s;p=prior.p

def rows(fmt,docs,queries):
 model=idx.Index(fmt,docs);out=[]
 for q,k in queries:
  top,z,n,u,f,best,sf=model.features(q)
  features=np.concatenate([f,sf,np.array([float(n>=2),min(n,12)/12],np.float32)])
  out.append((q,k,best,model.decide(q),features))
 return out

def train(out=ROOT):
 docs={g[0]:g[2] for g in s.GROUPS};queries=[(q,g[0]) for g in s.GROUPS for q in g[1]]+[(q,None) for q in prior.v21.NEG];ds,qs=p.make(p.TRAIN,p.NEG)
 data=rows('fp32',docs,queries)+rows('fp32',ds,qs);x=np.stack([r[4] for r in data]);y=np.array([r[1]==r[2] for r in data],np.float32);w=np.zeros(x.shape[1],np.float32);b=np.zeros(1,np.float32);sw=np.where(y>0,.5/y.mean(),.5/(1-y.mean())).astype(np.float32)
 for _ in range(800):
  e=(prior.v21.sigmoid(x@w+b)-y)*sw/len(y);w-=.25*(x.T@e+.002*w);b-=.25*e.sum()
 save_file({'weight':w,'bias':b},str(out/'rescue27-fp32.safetensors'));scale=max(float(abs(w).max())/127,1e-8);save_file({'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':np.array([scale],np.float32),'bias':b},str(out/'rescue27-int8.safetensors'))

def eval(fmt):
 d=load_file(str(ROOT/f'rescue27-{fmt}.safetensors'));w=d['weight'].astype(np.float32)*d.get('scale',1.);b=d['bias'];cal,sets=prior.sets();sets['fresh24']=p.make(p24.FRESH,p24.NEG)
 calibration=[r for ds,qs in cal for r in rows(fmt,ds,qs)]
 def prob(r):return float(prior.v21.sigmoid(r[4]@w+b).item())
 # Zero incorrect rescue acceptance on calibration, no thresholds selected on final suites.
 t=float(np.nextafter(np.float32(max(prob(r) for r in calibration if r[1]!=r[2])),np.float32(np.inf)))
 def score(ds,qs):
  result=[]
  for q,k,best,base,x in rows(fmt,ds,qs):
   v=prob((q,k,best,base,x));pred=base or (best if v>=t and x[-2] else None);result.append(dict(query=q,expected=k,baseline=base,prediction=pred,probability=v))
  return dict(positive_total=sum(r['expected'] is not None for r in result),baseline_correct=sum(r['expected'] is not None and r['baseline']==r['expected'] for r in result),accepted_correct=sum(r['expected'] is not None and r['prediction']==r['expected'] for r in result),wrong_accepted=sum(r['prediction'] is not None and r['prediction']!=r['expected'] for r in result),negative_total=sum(r['expected'] is None for r in result),negative_rejected=sum(r['expected'] is None and r['prediction'] is None for r in result),results=result)
 return {'threshold':t,'suites':{k:score(ds,qs) for k,(ds,qs) in sets.items()},'large':{str(size):score(*p26.corpus(size)) for size in (64,128,256)}}
if __name__=='__main__':
 train();report={f:eval(f) for f in ('fp32','int8')};(ROOT/'benchmark27.json').write_text(json.dumps(report,indent=2)+'\n')
 for f,v in report.items():print(f,{k:{a:b for a,b in z.items() if a!='results'} for k,z in v['suites'].items()}, {k:{a:b for a,b in z.items() if a!='results'} for k,z in v['large'].items()})
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);train(d)
  for name in ('rescue27-fp32.safetensors','rescue27-int8.safetensors'):assert (ROOT/name).read_bytes()==(d/name).read_bytes()
 print('Repeated fit byte-identical')
