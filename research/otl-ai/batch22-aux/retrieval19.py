"""Learned pairwise reranker over semantic and lexical features; synthetic only."""
from pathlib import Path
import json,re,itertools
import numpy as np
from safetensors.numpy import save_file,load_file
import semantic18 as s,router17 as r,hybrid_v16 as lex
ROOT=Path(__file__).parent
# Distinct subjects, including two documents sharing each topic. No fitting on this set.
NEW={
 'boat-hull':'Inspect the hull of the boat for cracks before launch.', 'boat-engine':'Replace the boat engine oil after the specified running hours.',
 'ceramic-glaze':'Apply glaze evenly to the ceramic surface before firing.', 'ceramic-kiln':'Cool the ceramic kiln slowly after high temperature firing.',
 'orchard-prune':'Prune orchard branches in the dormant season.', 'orchard-water':'Irrigate orchard trees when the soil becomes dry.',
 'camera-sensor':'Remove camera sensor dust using an approved cleaning tool.', 'camera-lens':'Set camera aperture to control depth of field.',
 'bridge-deck':'Inspect bridge deck cracks after winter.', 'bridge-cable':'Check bridge cable tension during structural inspections.',
 'bee-hive':'Inspect hive frames for signs of disease.', 'bee-food':'Provide supplemental sugar syrup to a bee colony in a food shortage.'}
NEW_TEST=[('which guide covers cracks in a boat hull','boat-hull'),('where is the interval for boat oil changes','boat-engine'),('how should a glaze coat be put on pottery','ceramic-glaze'),('what is the proper kiln cooling process','ceramic-kiln'),('when to trim orchard branches','orchard-prune'),('how to water trees in an orchard','orchard-water'),('what tool removes sensor dust','camera-sensor'),('which lens setting governs depth of field','camera-lens'),('check cracks on the bridge roadway','bridge-deck'),('which bridge inspection measures tension','bridge-cable'),('how to check hive frames for illness','bee-hive'),('how to feed bees during a shortage','bee-food'),('what is a black hole',None),('who won the election',None),('boat maintenance',None),('ceramic firing',None),('orchard care',None),('bridge inspection',None)]
def features(enc,q,d):
 a,b=lex.terms(q),lex.terms(d);over=len(a&b);return np.array([float(enc.encode(q)@enc.encode(d)),over/max(1,len(a)),over/max(1,len(b)),over/max(1,len(a|b)),min(over,4)/4,float(r.feat(q)@r.feat(d))],np.float32)
def fit(fmt):
 enc=s.Encoder(ROOT/f'semantic-{fmt}.safetensors');train=[(g[0],p) for g in s.GROUPS for p in g[1]];x=[];y=[]
 for a,q in train:
  for b,d in train:
   if q==d:continue
   x.append(features(enc,q,d));y.append(float(a==b))
 x=np.stack(x);y=np.array(y,np.float32);w=np.zeros(x.shape[1],np.float32);bias=np.zeros(1,np.float32);sw=np.where(y>0,.5/y.mean(),.5/(1-y.mean())).astype(np.float32)
 for _ in range(800):
  pred=1/(1+np.exp(-np.clip(x@w+bias,-30,30)));e=(pred-y)*sw/len(y);w-=.4*(x.T@e+.002*w);bias-=.4*e.sum()
 return w,bias
def evaluate(fmt,w,bias):
 enc=s.Encoder(ROOT/f'semantic-{fmt}.safetensors');docs={g[0]:g[2] for g in s.GROUPS};cal=[(g[3],g[0]) for g in s.GROUPS]+[(q,None) for q in s.NEG_CAL];test=[(q,g[0]) for g in s.GROUPS for q in g[4]]+[(q,None) for q in s.NEG_TEST]
 def rank(q,ds):
  scores=sorted([(float((1/(1+np.exp(-np.clip(features(enc,q,d)@w+bias,-30,30)))).item()) ,k) for k,d in ds.items()],reverse=True);return scores[0][1],scores[0][0],scores[0][0]-scores[1][0]
 candidates=[]
 for t,m in itertools.product(np.linspace(.3,.95,14),[0,.02,.05,.1,.15,.2,.3]):
  pred=[(k,p if c>=t and gap>=m else None) for q,k in cal for p,c,gap in [rank(q,docs)]];fp=sum(k is None and p is not None for k,p in pred);tp=sum(k is not None and p==k for k,p in pred);candidates.append((-fp,tp,t,m))
 _,_,t,m=max(candidates)
 def score(rows,ds):
  results=[]
  for q,k in rows:
   p,c,gap=rank(q,ds);results.append({'q':q,'expected':k,'top':p,'predicted':p if c>=t and gap>=m else None,'score':c,'margin':gap})
  return {'top1':sum(x['top']==x['expected'] for x in results if x['expected'] is not None),'accepted_correct':sum(x['predicted']==x['expected'] for x in results if x['expected'] is not None),'positive_total':sum(x['expected'] is not None for x in results),'negative_abstained':sum(x['predicted'] is None for x in results if x['expected'] is None),'negative_total':sum(x['expected'] is None for x in results),'results':results}
 return {'threshold':float(t),'margin':m,'calibration':score(cal,docs),'prior':score(test,docs),'unseen_subjects':score(NEW_TEST,NEW)}
if __name__=='__main__':
 w,b=fit('fp32');save_file({'weight':w,'bias':b},str(ROOT/'rerank-fp32.safetensors'));scale=max(float(abs(w).max())/127,1e-8);q=np.clip(np.rint(w/scale),-127,127).astype(np.int8);save_file({'weight':q,'scale':np.array([scale],np.float32),'bias':b},str(ROOT/'rerank-int8.safetensors'));(ROOT/'rerank-benchmark.json').write_text(json.dumps({'fp32':evaluate('fp32',w,b),'int8':evaluate('int8',q.astype(np.float32)*scale,b)},indent=2)+'\n')
