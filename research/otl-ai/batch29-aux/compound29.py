"""Learned clause coverage veto for Batch27 retrieval; no production integration."""
import hashlib,json,re,tempfile,time
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
import rank28 as v28,rank27 as v27,rank23 as prior,rank20 as lex
ROOT=Path(__file__).resolve().parent
SPLIT=re.compile(r'\s+(?:and also|as well as|along with|and|plus|also)\s+|\s*;\s*',re.I)
TRAIN=[('bindery','binding clamps','checked for cracks','wiped after use'),('pump station','pressure gauges','calibrated every month','stored in padded cases'),('nursery','seed trays','rinsed before planting','stacked on wooden shelves'),('machine shop','lathe chucks','inspected before startup','cleaned using a dry brush'),('sound studio','microphone stands','tightened before recording','stored beside the console'),('dairy barn','milk hoses','washed after milking','hung on steel hooks')]
CAL=[('map archive','map drawers','labeled with region names','closed after inspection'),('watch repair','balance wheels','checked for wear','stored in covered containers'),('textile lab','fabric samples','measured before washing','kept in sealed bags')]
TEST=[('museum storage','display frames','examined for loose joints','wrapped in protective paper'),('solar workshop','panel brackets','checked for corrosion','stored on numbered racks'),('bicycle depot','wheel hubs','greased before assembly','inspected for damaged bearings'),('aquarium lab','filter cartridges','rinsed in clean water','replaced after thirty days'),('print archive','printing plates','cleaned before storage','marked with batch labels'),('theater workshop','stage cables','tested before rehearsal','coiled on wall hooks')]
MISSING=[['insurance policy number','retail price','factory identifier','owner telephone number','delivery tracking code'],['manufacturer warranty','purchase invoice','serial number'],['supplier address','replacement cost','patent reference','shipping fee','production date']]
def corpus(domains,missing):
 docs={}; rows=[]
 for i,(topic,obj,a,b) in enumerate(domains):
  key=f'{i}-a';docs[key]=f'{topic}: {obj} are {a}. The {obj} are {b}.';docs[f'{i}-b']=f'{topic}: cleaning tools are recorded in the daily maintenance register.'
  for sep in (' and ',' as well as ','; ',' plus '):
   rows.extend([(f'{obj} {a}{sep}{b}',key),(f'{obj} {b}{sep}{a}',key)])
   for m in missing:rows.extend([(f'{obj} {a}{sep}{m}',None),(f'{m}{sep}{obj} {b}',None)])
  rows.extend([(f'{obj} {a}',key),(f'{obj} {b}',key)])
 return docs,rows

def clauses(q):return [p for p in SPLIT.split(q.strip()) if p.strip()]
def features(q,doc):
 parts=clauses(q);dt=lex.tokens(doc);scores=[]
 for part in parts:
  qt=lex.tokens(part);a=[max((lex.fuzzy(t,u) for u in dt),default=0.) for t in qt];n=max(1,len(qt));scores.append([len(qt&dt)/n,sum(x>=.33 for x in a)/n,sum(x>=.66 for x in a)/n,float(np.mean(a)) if a else 0.])
 x=np.asarray(scores,np.float32);return np.concatenate([x.min(0),x.mean(0),x.max(0),[min(len(parts),4)/4]]).astype(np.float32)
def dataset(domains,missing):
 docs,rows=corpus(domains,missing);xx=[];yy=[]
 for q,key in rows:
  if len(clauses(q))<2:continue
  for k,doc in docs.items():xx.append(features(q,doc));yy.append(float(k==key))
 return np.stack(xx),np.asarray(yy,np.float32)
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def fit(out,steps=900,resume=False):
 x,y=dataset(TRAIN,MISSING[0]);fp=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest();w=np.zeros(x.shape[1],np.float32);b=np.zeros(1,np.float32);start=0
 if resume:
  z=load_file(str(out/'compound29-state.safetensors'));assert bytes(z['fingerprint']).decode()==fp;w,b,start=z['weight'],z['bias'],int(z['step'][0])
 sw=np.where(y>0,.5/y.mean(),.5/(1-y.mean())).astype(np.float32)
 for _ in range(start,steps):
  e=(sigmoid(x@w+b)-y)*sw/len(y);w-=.4*(x.T@e+.001*w);b-=.4*e.sum()
 scale=max(float(abs(w).max())/127,1e-8)
 save_file({'weight':w,'bias':b},str(out/'compound29-fp32.safetensors'));save_file({'weight':np.rint(w/scale).clip(-127,127).astype(np.int8),'scale':np.array([scale],np.float32),'bias':b},str(out/'compound29-int8.safetensors'));save_file({'weight':w,'bias':b,'step':np.array([steps],np.int64),'fingerprint':np.frombuffer(fp.encode(),np.uint8).copy()},str(out/'compound29-state.safetensors'))
def evaluate(fmt):
 model=load_file(str(ROOT/f'compound29-{fmt}.safetensors'));w=model['weight'].astype(np.float32)*model.get('scale',1);b=model['bias'];x,y=dataset(CAL,MISSING[1]);t=float(np.nextafter(np.float32(max(sigmoid(x@w+b)[y==0])),np.float32(np.inf)))
 base=load_file(str(ROOT/f'rescue27-{fmt}.safetensors'));bw=base['weight'].astype(np.float32)*base.get('scale',1);bb=base['bias'];bt=json.loads((ROOT/'benchmark27.json').read_text())[fmt]['threshold'];old_report=json.loads((ROOT/'benchmark28.json').read_text())[fmt]['suites']
 _,sets=prior.sets();sets['fresh24']=v28.p.make(v28.p24.FRESH,v28.p24.NEG);sets['fresh28']=v28.corpus(v28.TEST,True);sets['fresh29']=corpus(TEST,MISSING[2])
 def score(name,docs,qs):
  results=[]
  # Historical predictions are from exact, independently qualified artifact.
  if name in old_report:
   pairs=[(r['query'],r['expected'],r['prior']) for r in old_report[name]['results']];assert [(q,k) for q,k,_ in pairs]==qs
  else:
   pairs=[(q,k,baseline or (best if float(sigmoid(feat@bw+bb).item())>=bt and feat[-2] else None)) for q,k,best,baseline,feat in v27.rows(fmt,docs,qs)]
  for q,k,old in pairs:
   pred=old;prob=None
   if old is not None and len(clauses(q))>1:
    prob=float(sigmoid(features(q,docs[old])@w+b).item());pred=old if prob>=t else None
   results.append(dict(query=q,expected=k,prior=old,prediction=pred,probability=prob))
  return dict(positive_total=sum(r['expected'] is not None for r in results),prior_correct=sum(r['expected'] is not None and r['prior']==r['expected'] for r in results),accepted_correct=sum(r['expected'] is not None and r['prediction']==r['expected'] for r in results),prior_wrong=sum(r['prior'] is not None and r['prior']!=r['expected'] for r in results),wrong_accepted=sum(r['prediction'] is not None and r['prediction']!=r['expected'] for r in results),negative_total=sum(r['expected'] is None for r in results),results=results)
 return {'threshold':t,'calibration_examples':len(y),'suites':{n:score(n,*pair) for n,pair in sets.items()}}
if __name__=='__main__':
 start=time.monotonic();fit(ROOT)
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);fit(d,317);fit(d,900,True)
  for n in ('fp32','int8','state'):assert (d/f'compound29-{n}.safetensors').read_bytes()==(ROOT/f'compound29-{n}.safetensors').read_bytes(),n
 report={f:evaluate(f) for f in ('fp32','int8')};report['training']={'steps':900,'candidate_pairs':len(dataset(TRAIN,MISSING[0])[1]),'recovery_exact':True,'elapsed_seconds':time.monotonic()-start};(ROOT/'benchmark29.json').write_text(json.dumps(report,indent=2)+'\n')
 for f in ('fp32','int8'):print(f,{k:{a:b for a,b in v.items() if a!='results'} for k,v in report[f]['suites'].items()})
 print(report['training'])
