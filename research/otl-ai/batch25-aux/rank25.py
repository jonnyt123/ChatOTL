"""Prepare embeddings once per text; exact parity against Batch24."""
import json,time,statistics
from pathlib import Path
from collections import Counter
import numpy as np
import rank24 as prev
from safetensors.numpy import load_file
ROOT=Path(__file__).resolve().parent
class Index(prev.Index):
 def __init__(self,fmt,docs):
  if not 2<=len(docs)<=256:raise ValueError('need 2-256 documents')
  self.fmt=fmt;self.docs=dict(docs);self.keys=list(docs);self.model=prev.p.Ranker(fmt);self.enc=self.model.f.enc;self.dt={k:prev.p.tokens(t) for k,t in docs.items()};self.df=Counter(t for ts in self.dt.values() for t in ts);self.vectors={}
  for k,t in docs.items():
   h=prev.r.feat(t);z=h@self.enc.w;self.vectors[k]=(z/max(float(np.linalg.norm(z)),1e-8),h)
  self.weights=[]
  for name in ('gate','consensus'):
   d=load_file(str(ROOT/f'{name}-{fmt}.safetensors'));self.weights.append((d['weight'].astype(np.float32)*d.get('scale',1),d['bias']))
  self.thresholds=json.loads((ROOT/'baseline-benchmark.json').read_text())[fmt]['thresholds']
 def decide(self,q):
  top,z,n,u,f,_,_=self.features(q);(w,b),(c,d)=self.weights;t=self.thresholds;prob=float(prev.v21.sigmoid(z@w+b).item());consensus=float(prev.v21.sigmoid(f@c+d).item());ok=(n>=2 and u>=1 and prob>=t['base_probability'] and float(z[1])>=t['base_margin']) or (n>=2 and bool(f[-3]) and consensus>=t['consensus'] and float(f[-5])>=t['semantic'] and float(f[-4])>=t['semantic_margin']);return top if ok else None

def benchmark():
 report={}
 for fmt in ('fp32','int8'):
  cal,sets=prev.prior.sets();docs,qs=prev.p.make(prev.FRESH,prev.NEG);sets['fresh24']=(docs,qs);scores={};n=0
  for name,(ds,rows) in sets.items():
   a=prev.Index(fmt,ds);b=Index(fmt,ds);tp=fp=neg=0
   for q,k in rows:
    prev.parity(a.features(q),b.features(q));pred=b.decide(q);assert pred==prev.decide(a,q,fmt);n+=1;tp+=int(k is not None and pred==k);fp+=int(pred is not None and pred!=k);neg+=int(k is None and pred is None)
   scores[name]={'correct_accepted':tp,'wrong_accepted':fp,'negative_rejected':neg}
  scale=[]
  for size in (12,24,64,128,256):
   ds=dict(list(docs.items())[:size]);ds.update({f'decoy-{i}':f'Equipment section {i} describes '+(' '.join([f'{word}{i}' for word in ['inspection','maintenance','replacement','alignment','commissioning','quality','documentation','measuring','workshop','reference']])*6) for i in range(size-len(ds))});build={'old':[],'new':[]};lat={'old':[],'new':[]}
   for j in range(3):
    for label,cls in ([('old',prev.Index),('new',Index)] if j%2==0 else [('new',Index),('old',prev.Index)]):
     start=time.perf_counter_ns();idx=cls(fmt,ds);build[label].append((time.perf_counter_ns()-start)/1e6)
   a=prev.Index(fmt,ds);b=Index(fmt,ds)
   for j,(q,_) in enumerate(qs[:24]):
    vals={}
    for label,idx in ([('old',a),('new',b)] if j%2==0 else [('new',b),('old',a)]):
     start=time.perf_counter_ns();vals[label]=prev.decide(idx,q,fmt) if label=='old' else idx.decide(q);lat[label].append((time.perf_counter_ns()-start)/1e6)
    assert vals['old']==vals['new'];prev.parity(a.features(q),b.features(q));n+=1
   scale.append({'documents':size,'build_ms':{k:statistics.median(v) for k,v in build.items()},'decision_ms':{k:statistics.median(v) for k,v in lat.items()}})
  report[fmt]={'paired_comparisons':n,'suites':scores,'scale':scale}
 (ROOT/'benchmark25.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':benchmark()
