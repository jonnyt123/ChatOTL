"""Prepared per-corpus retrieval and alternate learned semantic confidence, research only."""
from pathlib import Path
from collections import Counter
import itertools,json,math,time,tempfile
import numpy as np
from safetensors.numpy import load_file
import rank22 as prev,rank21 as v21,rank20 as p,semantic18 as s,router17 as r,retrieval19 as old
ROOT=Path(__file__).resolve().parent
# All corpora are synthetic; no cross-owner cache or persistent customer content.
class Index:
 def __init__(self,fmt,docs):
  if not 2<=len(docs)<=256:raise ValueError('need 2-256 documents')
  self.fmt=fmt;self.docs=dict(docs);self.keys=list(docs);self.enc=s.Encoder(ROOT/f'semantic-{fmt}.safetensors');self.model=p.Ranker(fmt);self.dt={k:p.tokens(t) for k,t in docs.items()};self.df=Counter(t for ts in self.dt.values() for t in ts);self.vectors={k:(self.enc.encode(t),r.feat(t)) for k,t in docs.items()}
 def features(self,q):
  a=p.tokens(q);n=len(self.docs);den=max(1,sum(1+math.log((n+1)/(self.df[t]+1)) for t in a));qe=self.enc.encode(q);qh=r.feat(q);rows=[];sem=[];align=[]
  for k in self.keys:
   b=self.dt[k];de,dh=self.vectors[k];common=a&b;weighted=sum(1+math.log((n+1)/(self.df[t]+1)) for t in common);best=[max((p.fuzzy(t,u) for u in b),default=0.) for t in a];similarity=float(qe@de);sem.append(similarity);align.append([max((p.fuzzy(t,u) for u in b),default=0.) for t in sorted(a)])
   rows.append([similarity,float(qh@dh),len(common)/max(1,len(a)),len(common)/max(1,len(b)),weighted/den,min(weighted/5,1),float(np.mean(best)) if best else 0.,max(best,default=0.),sum(v>=.33 for v in best)/max(1,len(a))])
  x=np.array(rows,np.float32);x=np.concatenate([x,x-x.max(0,keepdims=True)],1);scores=v21.sigmoid(x@self.model.w+self.model.b);order=np.argsort(-scores,kind='stable');i=order[0];top=self.keys[i];score=float(scores[i]);gap=float(scores[i]-scores[order[1]]);aligned=np.array(align,np.float32);own=aligned[i];other=np.max(np.delete(aligned,i,axis=0),axis=0);uni=int(((own>=.66)&(other<.66)).sum());shared=(own>=.66)&(other>=.66);nt=len(a)
  z=np.array([score,gap,min(nt,8)/8,min(uni,4)/4,uni/max(nt,1),float(own.mean()) if nt else 0.,float((own-other).clip(0,1).sum())/max(nt,1),float(shared.sum())/max(nt,1),float((own>=.66).sum())/max(nt,1)],np.float32)
  ranked=sorted([(c,k) for c,k in zip(sem,self.keys)],key=lambda x:(-x[0],x[1]));best=ranked[0][1];sv=sem[i];margin=sv-max(c for c,k in ranked if k!=top);f=np.concatenate([z,np.array([sv,margin,float(top==best),ranked[0][0],ranked[0][0]-ranked[1][0]],np.float32)])
  # Separate semantic top candidate and learned features; no document identity.
  j=self.keys.index(best);ar=aligned[j];other=np.max(np.delete(aligned,j,axis=0),axis=0);sf=np.array([ranked[0][0],ranked[0][0]-ranked[1][0],float(best==top),float(scores[j]),float(scores[j]-max(scores[k] for k in range(len(scores)) if k!=j)),min(nt,8)/8,float(ar.mean()) if nt else 0.,float((ar-other).clip(0,1).sum())/max(nt,1)],np.float32)
  return top,z,nt,uni,f,best,sf

def fit(out=ROOT):
 ds,qs=p.make(p.TRAIN,p.NEG);domains=[(ds,qs),({g[0]:' '.join(g[1][:3]) for g in s.GROUPS},[(q,g[0]) for g in s.GROUPS for q in g[1][3:]]+[(q,None) for q in v21.NEG])];x=[];y=[]
 for docs,rows in domains:
  idx=Index('fp32',docs)
  for q,k in rows:
   *_,best,z=idx.features(q);x.append(z);y.append(float(best==k))
 x=np.stack(x);y=np.asarray(y,np.float32);w=np.zeros(x.shape[1],np.float32);b=np.zeros(1,np.float32);sw=np.where(y>0,.5/y.mean(),.5/(1-y.mean())).astype(np.float32)
 for _ in range(1000):
  e=(v21.sigmoid(x@w+b)-y)*sw/len(y);w-=.3*(x.T@e+.002*w);b-=.3*e.sum()
 r.atomic(out/'alternate-fp32.safetensors',{'weight':w,'bias':b});scale=max(float(abs(w).max())/127,1e-8);r.atomic(out/'alternate-int8.safetensors',{'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':np.array([scale],np.float32),'bias':b})

FRESH=[('instrument case','Instrument case hinges require periodic lubrication.','Instrument case foam lining must be replaced when compressed.','what hinges should be oiled periodically','which lining is replaced when compressed','instrument case maintenance'),('water wheel','Water wheel axle bearings need inspection for wear.','Water wheel sluice gates must move freely.','which bearings should be checked for wear','what gates need unrestricted motion','water wheel servicing'),('ice rink','Ice rink refrigeration pipes should be inspected for leaks.','Ice rink boards need secure fasteners.','what pipes should be checked for leaks','what needs secure fasteners around the rink','ice rink maintenance'),('laboratory balance','Laboratory balance pans should be clean before weighing.','Laboratory balance feet must be adjusted until level.','what should be clean before weighing','what feet need adjustment to level the instrument','laboratory balance procedure'),('harbor crane','Harbor crane lifting hooks are inspected for deformation.','Harbor crane electrical cables must be protected from abrasion.','what hooks need deformation inspection','which cables need abrasion protection','harbor crane checks'),('greenhouse','Greenhouse roof vents must be open during hot weather.','Greenhouse irrigation emitters need flushing to remove sediment.','which vents open during heat','what needs flushing to remove sediment','greenhouse upkeep')]
# Independent synthetic negatives with a mixture of unrelated and plausible domain words.
NEG=['what are the current election results in Canada','what is the forecast for a distant star','who won the last football championship','what is the release date of a fictional film','tell me the live price of platinum','what are next month’s lottery numbers','who painted an imaginary portrait','how do black holes form','what is the capital of a fictional country','describe an ancient myth','how do jellyfish reproduce','what is a chess endgame','identify a mountain on Mars','what is the speed of a spacecraft','which isotope has the longest half life','how do whales communicate']
NEG+=['what is the '+attr+' of the '+topic for topic in ('instrument case','water wheel','ice rink','laboratory balance','harbor crane','greenhouse') for attr in ('purchase price','manufacturer warranty','serial number','delivery date','insurance premium','patent number','retail color','shipping cost')]
NEG+=['who manufactured the '+topic for topic in ('instrument case','water wheel','ice rink','laboratory balance','harbor crane','greenhouse')]

def sets():
 docs={g[0]:g[2] for g in s.GROUPS};cal=[(g[3],g[0]) for g in s.GROUPS]+[(q,None) for q in s.NEG_CAL];c1,q1=p.make(p.CAL,v21.NEG);c2,q2=p.make(v21.CAL,v21.NEG);d3,q3=p.make(p.FRESH,v21.NEG);d4,q4=p.make(v21.FRESH,v21.NEG);d5,q5=p.make(prev.FRESH,prev.NEG);d6,q6=p.make(FRESH,NEG);historical=[(q,g[0]) for g in s.GROUPS for q in g[4]]+[(q,None) for q in s.NEG_TEST]
 return [(docs,cal),(c1,q1),(c2,q2)],{'prior':(docs,historical),'previous_unseen':(old.NEW,old.NEW_TEST),'batch20_fresh':(d3,q3),'batch21_fresh':(d4,q4),'batch22_fresh':(d5,q5),'fresh23':(d6,q6)}

def evaluate(fmt):
 def params(n):
  d=load_file(str(ROOT/f'{n}-{fmt}.safetensors'));return d['weight'].astype(np.float32)*d.get('scale',1.),d['bias']
 w,b=params('gate');wc,bc=params('consensus');wa,ba=params('alternate');cal,final=sets()
 thresholds=json.loads((ROOT/'baseline-benchmark.json').read_text())[fmt]['thresholds']
 def cache(ds,qs):
  idx=Index(fmt,ds);rows=[]
  for q,k in qs:
   t=time.perf_counter_ns();top,z,n,u,f,best,sf=idx.features(q);prob=float(v21.sigmoid(z@w+b).item());consensus=float(v21.sigmoid(f@wc+bc).item());alt=float(v21.sigmoid(sf@wa+ba).item());ms=(time.perf_counter_ns()-t)/1e6
   base=(n>=2 and u>=1 and prob>=thresholds['base_probability'] and float(z[1])>=thresholds['base_margin']) or (n>=2 and bool(f[-3]) and consensus>=thresholds['consensus'] and float(f[-5])>=thresholds['semantic'] and float(f[-4])>=thresholds['semantic_margin'])
   rows.append(dict(query=q,expected=k,top=top,best=best,baseline=top if base else None,alternate=alt,semantic=float(sf[0]),margin=float(sf[1]),agree=bool(sf[2]),terms=n,ms=ms))
  return rows
 cc=[x for ds,qs in cal for x in cache(ds,qs)]
 def predict(x,t,s0,m):return x['baseline'] or (x['best'] if x['terms']>=2 and x['alternate']>=t and x['semantic']>=s0 and x['margin']>=m else None)
 opts=[]
 for t,s0,m in itertools.product(np.linspace(.4,.99,31),[.65,.7,.75,.8,.85,.9,.95],[.05,.1,.15,.2,.25,.3,.4]):
  pred=[predict(x,t,s0,m) for x in cc];bad=sum(v is not None and v!=x['expected'] for v,x in zip(pred,cc));good=sum(v is not None and v==x['expected'] for v,x in zip(pred,cc));opts.append((-bad,good,t,s0,m))
 _,_,t,s0,m=max(opts)
 def score(rows):
  for x in rows:x['prediction']=predict(x,t,s0,m)
  pos=[x for x in rows if x['expected'] is not None];neg=[x for x in rows if x['expected'] is None]
  return dict(baseline_correct=sum(x['baseline']==x['expected'] for x in pos),accepted_correct=sum(x['prediction']==x['expected'] for x in pos),positive_total=len(pos),baseline_wrong=sum(x['baseline'] is not None and x['baseline']!=x['expected'] for x in rows),accepted_wrong=sum(x['prediction'] is not None and x['prediction']!=x['expected'] for x in rows),negative_abstained=sum(x['prediction'] is None for x in neg),negative_total=len(neg),median_ms=float(np.median([x['ms'] for x in rows])),results=rows)
 return dict(thresholds={'probability':float(t),'semantic':s0,'margin':m},calibration=score(cc),**{k:score(cache(ds,qs)) for k,(ds,qs) in final.items()})

def benchmark_cache(fmt):
 cal,final=sets();rr=[]
 for ds,qs in cal+list(final.values()):
  start=time.perf_counter_ns();idx=Index(fmt,ds);build=(time.perf_counter_ns()-start)/1e6;model=p.Ranker(fmt);enc=s.Encoder(ROOT/f'semantic-{fmt}.safetensors')
  for i,(q,k) in enumerate(qs):
   # Alternate execution order; prior model already caches ranker vectors but not consensus embeddings.
   a=b=None;times={}
   for method in (('reference','cached') if i%2==0 else ('cached','reference')):
    t=time.perf_counter_ns()
    if method=='reference':a=prev.features(model,enc,q,ds)
    else:b=idx.features(q)[:5]
    times[method]=(time.perf_counter_ns()-t)/1e6
   assert a[0]==b[0] and a[2:4]==b[2:4] and np.allclose(a[1],b[1],rtol=0,atol=1e-7) and np.allclose(a[4],b[4],rtol=0,atol=1e-7),(q,a,b)
   rr.append(dict(query=q,build_ms=build,**times))
 return dict(comparisons=len(rr),reference_median_ms=float(np.median([x['reference'] for x in rr])),cached_median_ms=float(np.median([x['cached'] for x in rr])),reference_p95_ms=float(np.percentile([x['reference'] for x in rr],95)),cached_p95_ms=float(np.percentile([x['cached'] for x in rr],95)),results=rr)
if __name__=='__main__':
 fit();out={f:evaluate(f) for f in ('fp32','int8')};cache={f:benchmark_cache(f) for f in ('fp32','int8')};(ROOT/'benchmark.json').write_text(json.dumps(out,indent=2)+'\n');(ROOT/'cache-benchmark.json').write_text(json.dumps(cache,indent=2)+'\n')
 for f,v in out.items():print(f,{k:{a:b for a,b in x.items() if a!='results'} for k,x in v.items()})
 for f,v in cache.items():print(f,{k:x for k,x in v.items() if k!='results'})
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);fit(d)
  for n in ('alternate-fp32.safetensors','alternate-int8.safetensors'):assert (d/n).read_bytes()==(ROOT/n).read_bytes(),n
 print('Repeat fit byte-identical')
