"""Cross-domain learned pairwise reranking with same-topic hard negatives."""
import json,math,re,itertools,time
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
from safetensors.numpy import load_file
import semantic18 as s, retrieval19 as old,router17 as r,hybrid_v16 as lex
ROOT=Path(__file__).resolve().parent
# Each item is two competing document passages, two independent queries, and an ambiguous query.
TRAIN=[
('solar panel','Clean the solar panel surface with a soft brush to remove dust.','Solar panel wiring must be isolated before replacing a connector.','how to remove dirt from the panel','what precautions apply to a panel electrical connector','solar panel care'),
('swimming pool','Check swimming pool chlorine concentration daily using a test kit.','Clean the swimming pool filter by backwashing once pressure rises.','how often to measure chlorine in the pool','what is the procedure for washing the pool filter','pool maintenance'),
('air conditioner','Replace the air conditioner intake filter when airflow falls.','The air conditioner drain pipe must be cleared to prevent water overflow.','which guide covers low airflow and the air filter','how to prevent water from overflowing the drain','air conditioner service'),
('document archive','An archive document can be restored from a version history backup.','An archive document may be shared only with authorized employees.','where is the backup recovery process for archived documents','what are the rules on employee access to archived documents','document archive'),
('train station','The train station platform departure displays show current boarding times.','The train station ticket office handles fare refunds and exchanges.','where to see when the train boards','how to exchange a train ticket or obtain a refund','train station information'),
('wood floor','Use a damp cloth rather than excess water on a wood floor.','Refinish a scratched wood floor by sanding and applying a protective coat.','which cleaning method avoids excess moisture on wood','how to repair scratches and apply a new floor finish','wood floor care'),
('laptop','A laptop battery must be disconnected before replacing internal components.','A laptop display brightness can be adjusted from the power settings.','what to disconnect when repairing the laptop internals','how to change laptop screen brightness','laptop instructions'),
('greenhouse','Greenhouse temperature is regulated through vents and circulation fans.','Greenhouse irrigation must maintain moisture near plant roots.','which controls keep greenhouse air cool','what is the watering guidance for greenhouse roots','greenhouse management'),
('medical clinic','Clinic appointments must be confirmed by calling reception.','Clinic prescription refills require a request through the patient portal.','how to confirm a doctor appointment','where can a patient ask for another prescription','clinic procedure'),
('vehicle','The vehicle brake pads must be inspected for wear during service.','The vehicle coolant level must be checked with a cold engine.','where is the procedure for checking brake pad thickness','when should the engine coolant be inspected','vehicle servicing'),
('library','Library books can be renewed unless another borrower has a hold.','Library meeting rooms must be reserved using the online schedule.','how can a borrower extend a library loan','what is the reservation process for a meeting room','library policies'),
('shipping','Shipping cartons must have a durable label with the recipient address.','Shipping invoices must specify declared value for customs clearance.','how to address the shipping box','what value must be reported on shipping customs paperwork','shipping requirements')]
CAL=[
('airport','Airport luggage must be weighed before checking it at the counter.','Airport boarding passes show the departure gate and boarding time.','where is the rule for bag weight at check-in','which pass identifies the departure gate','airport procedures'),
('workshop','Workshop drills require eye protection when cutting holes.','Workshop grinders require inspection of the abrasive wheel before use.','what eye protection is required for drilling','which component must be inspected on a grinder','workshop safety'),
('water tank','Water tank overflow outlets must remain clear of leaves.','Water tank inlet valves should be closed before disconnecting supply pipes.','how to prevent leaves blocking a tank overflow','what valve should be closed before supply pipe repair','water tank maintenance'),
('school','School attendance records should be updated each morning.','School equipment loans require a signed form from the borrower.','when should student attendance be recorded','what form is needed to borrow school equipment','school policies')]
FRESH=[
('elevator','Elevator doors must be inspected for obstructions during service.','Elevator hoist ropes must be examined for broken strands.','which elevator inspection checks for debris at the doors','where is the rule about damaged elevator ropes','elevator safety'),
('aquarium','Aquarium lights should run on a daily timer to support plants.','Aquarium aeration pumps maintain dissolved oxygen in the water.','how to set the lighting schedule for aquarium plants','what equipment raises oxygen in the fish tank','aquarium care'),
('piano','Piano tuning adjusts string tension to the required pitch.','Piano keys should be cleaned using a slightly damp cloth.','how to change tension to tune piano strings','what cloth is recommended for cleaning the keys','piano maintenance'),
('bicycle','Bicycle tire pressure should be checked with a gauge before riding.','Bicycle chain lubricant must be applied sparingly after cleaning.','where is the guidance about checking tire pressure','how much lubricant to use on the bike chain','bicycle upkeep'),
('refrigerator','Refrigerator condenser coils should be cleaned to improve heat dissipation.','Refrigerator door seals should be inspected for air leaks.','which part needs cleaning for refrigerator heat transfer','where to inspect for air leakage around the door','refrigerator service'),
('museum','Museum ceramic displays are cleaned with a dry soft brush.','Museum textiles are stored away from direct sunlight.','how to dust ceramic exhibits','what light conditions are required when storing fabrics','museum conservation')]
NEG=['explain black hole radiation','who wrote a novel about a wizard','forecast the stock market tomorrow','what is the population of a distant planet']
def make(items,extra=()):
 docs={};rows=[]
 for i,(_,d1,d2,q1,q2,amb) in enumerate(items):
  docs[f'{i}-a']=d1;docs[f'{i}-b']=d2;rows.extend([(q1,f'{i}-a'),(q2,f'{i}-b'),(amb,None)])
 return docs,rows+[(q,None) for q in extra]
@lru_cache(maxsize=4096)
def tokens(text):
 out=[]
 for t in re.findall(r'[a-z0-9]+',text.lower()):
  if t in lex.STOP or t in {'how','when','which','where','why','should','must','can','could','does','need','required','applies','guidance','rules','information','care','procedure','procedures','maintenance','service','instructions','requirements'}:continue
  if len(t)>5:
   for suf in ('ing','ed','es','s'):
    if t.endswith(suf) and len(t)-len(suf)>=4:t=t[:-len(suf)];break
  out.append(t)
 return frozenset(out)
@lru_cache(maxsize=8192)
def chars(w):return frozenset(w[i:i+3] for i in range(len(w)-2))
def fuzzy(a,b):
 if a==b:return 1.
 aa,bb=chars(a),chars(b);return len(aa&bb)/max(1,len(aa|bb)) if len(a)>3 and len(b)>3 else 0.
class Features:
 def __init__(self,fmt):self.enc=s.Encoder(ROOT/f'semantic-{fmt}.safetensors');self.cache={}
 def vec(self,t):
  if t not in self.cache:self.cache[t]=(self.enc.encode(t),r.feat(t))
  return self.cache[t]
 def pairs(self,q,docs):
  a=tokens(q);dt={k:tokens(t) for k,t in docs.items()};df=Counter(t for ts in dt.values() for t in ts);n=len(docs);den=max(1,sum(1+math.log((n+1)/(df[t]+1)) for t in a));qe,qh=self.vec(q);rows=[]
  for k,d in docs.items():
   b=dt[k];de,dh=self.vec(d);common=a&b;weighted=sum(1+math.log((n+1)/(df[t]+1)) for t in common);best=[max((fuzzy(t,u) for u in b),default=0.) for t in a]
   # Domain-independent coverage, overlap and latent similarity. No document identity features.
   rows.append([float(qe@de),float(qh@dh),len(common)/max(1,len(a)),len(common)/max(1,len(b)),weighted/den, min(weighted/5,1),float(np.mean(best)) if best else 0.,max(best,default=0.),sum(v>=.33 for v in best)/max(1,len(a))])
  x=np.array(rows,np.float32);return np.concatenate([x,x-x.max(0,keepdims=True)],1)
def fit(out=ROOT):
 f=Features('fp32');train=[];pair=[];lab=[];docs,queries=make(TRAIN,NEG)
 for ds,rows in [(docs,queries)]+[({g[0]:' '.join(g[1][:3]) for g in s.GROUPS},[(q,g[0]) for g in s.GROUPS for q in g[1][3:]]+[(q,None) for q in NEG])]:
  for q,key in rows:
   x=f.pairs(q,ds);keys=list(ds);y=np.array([k==key for k in keys],np.float32);train.extend(x);lab.extend(y)
   if key is not None:
    pos=keys.index(key);pair.extend(x[pos]-x[i] for i in range(len(keys)) if i!=pos)
 x=np.asarray(train,np.float32);y=np.array(lab,np.float32);z=np.asarray(pair,np.float32);w=np.zeros(x.shape[1],np.float32);b=np.zeros(1,np.float32);weight=np.where(y>0,.5/y.mean(),.5/(1-y.mean())).astype(np.float32)
 sigmoid=lambda t:1/(1+np.exp(-np.clip(t,-30,30)))
 for _ in range(1200):
  err=(sigmoid(x@w+b)-y)*weight/len(y);pw=(sigmoid(z@w)-1)/len(z);w-=.18*(x.T@err+.65*(z.T@pw)+.002*w);b-=.18*err.sum()
 r.atomic(out/'rank-fp32.safetensors',{'weight':w,'bias':b});sc=max(float(abs(w).max())/127,1e-8);r.atomic(out/'rank-int8.safetensors',{'weight':np.clip(np.rint(w/sc),-127,127).astype(np.int8),'scale':np.array([sc],np.float32),'bias':b})
class Ranker:
 def __init__(self,fmt):
  d=load_file(str(ROOT/f'rank-{fmt}.safetensors'));self.w=d['weight'].astype(np.float32)*d.get('scale',1.);self.b=d['bias'];self.f=Features(fmt)
 def rank(self,q,ds):
  x=self.f.pairs(q,ds);scores=1/(1+np.exp(-np.clip(x@self.w+self.b,-30,30)));order=np.argsort(-scores,kind='stable');return list(ds)[order[0]],float(scores[order[0]]),float(scores[order[0]]-scores[order[1]])
def run(fmt):
 m=Ranker(fmt);docs={g[0]:g[2] for g in s.GROUPS};cal1=[(g[3],g[0]) for g in s.GROUPS]+[(q,None) for q in s.NEG_CAL];d2,cal2=make(CAL,['identify an imaginary crystal','what happened in ancient Rome','who won a baseball game']);d3,fresh=make(FRESH,['identify a fictional monster','what are tomorrow’s winning lottery numbers','which star is closest to the sun','describe a political election']);prior=[(q,g[0]) for g in s.GROUPS for q in g[4]]+[(q,None) for q in s.NEG_TEST]
 # Threshold chosen exclusively on historical and independent calibration, with zero false acceptance first.
 def cache(rows,ds):
  out=[]
  for q,k in rows:
   t=time.perf_counter_ns();p,c,gap=m.rank(q,ds);out.append(dict(query=q,expected=k,top=p,score=c,margin=gap,ms=(time.perf_counter_ns()-t)/1e6))
  return out
 cal=cache(cal1,docs)+cache(cal2,d2);options=[]
 for t,gap in itertools.product(np.arange(.25,.96,.05),[0,.02,.05,.08,.12,.16,.20,.25,.30]):
  accepted=[x for x in cal if x['score']>=t and x['margin']>=gap];bad=sum(x['expected']!=x['top'] for x in accepted);good=sum(x['expected']==x['top'] for x in accepted);options.append((-bad,good,t,gap))
 _,_,threshold,margin=max(options)
 def score(rows):
  for x in rows:x['prediction']=x['top'] if x['score']>=threshold and x['margin']>=margin else None
  pos=[x for x in rows if x['expected'] is not None];neg=[x for x in rows if x['expected'] is None];return dict(top1=sum(x['top']==x['expected'] for x in pos),accepted_correct=sum(x['prediction']==x['expected'] for x in pos),accepted_wrong=sum(x['prediction'] is not None and x['prediction']!=x['expected'] for x in rows),positive_total=len(pos),negative_abstained=sum(x['prediction'] is None for x in neg),negative_total=len(neg),median_ms=float(np.median([x['ms'] for x in rows])),p95_ms=float(np.percentile([x['ms'] for x in rows],95)),results=rows)
 return dict(threshold=float(threshold),margin=margin,calibration=score(cal),prior=score(cache(prior,docs)),previous_unseen=score(cache(old.NEW_TEST,old.NEW)),fresh=score(cache(fresh,d3)))
if __name__=='__main__':
 import tempfile
 fit();report={f:run(f) for f in ('fp32','int8')};(ROOT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
 for f,v in report.items():print(f,{k:{a:b for a,b in x.items() if a!='results'} for k,x in v.items() if isinstance(x,dict)})
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);fit(d)
  for n in ('rank-fp32.safetensors','rank-int8.safetensors'):assert (d/n).read_bytes()==(ROOT/n).read_bytes(),n
 print('Repeat fit byte-identical')
