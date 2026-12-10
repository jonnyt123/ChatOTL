"""Bounded per-corpus retrieval index; remove redundant fuzzy alignment work."""
import json, math, time, tracemalloc, gc, random
from pathlib import Path
import numpy as np
import rank23 as prior, rank22 as prev, rank21 as v21, rank20 as p, semantic18 as s, router17 as r
from safetensors.numpy import load_file
ROOT=Path(__file__).resolve().parent
class Index(prior.Index):
 def features(self,q):
  a=p.tokens(q);ordered=sorted(a);n=len(self.docs);den=max(1,sum(1+math.log((n+1)/(self.df[t]+1)) for t in a));qe=self.enc.encode(q);qh=r.feat(q);rows=[];sem=[];align=[]
  for k in self.keys:
   b=self.dt[k];de,dh=self.vectors[k];common=a&b;weighted=sum(1+math.log((n+1)/(self.df[t]+1)) for t in common);best_by_term={t:max((p.fuzzy(t,u) for u in b),default=0.) for t in a};best=[best_by_term[t] for t in a];similarity=float(qe@de);sem.append(similarity);align.append([best_by_term[t] for t in ordered])
   rows.append([similarity,float(qh@dh),len(common)/max(1,len(a)),len(common)/max(1,len(b)),weighted/den,min(weighted/5,1),float(np.mean(best)) if best else 0.,max(best,default=0.),sum(v>=.33 for v in best)/max(1,len(a))])
  x=np.array(rows,np.float32);x=np.concatenate([x,x-x.max(0,keepdims=True)],1);scores=v21.sigmoid(x@self.model.w+self.model.b);order=np.argsort(-scores,kind='stable');i=order[0];top=self.keys[i];score=float(scores[i]);gap=float(scores[i]-scores[order[1]]);aligned=np.array(align,np.float32);own=aligned[i];other=np.max(np.delete(aligned,i,axis=0),axis=0);uni=int(((own>=.66)&(other<.66)).sum());shared=(own>=.66)&(other>=.66);nt=len(a)
  z=np.array([score,gap,min(nt,8)/8,min(uni,4)/4,uni/max(nt,1),float(own.mean()) if nt else 0.,float((own-other).clip(0,1).sum())/max(nt,1),float(shared.sum())/max(nt,1),float((own>=.66).sum())/max(nt,1)],np.float32)
  ranked=sorted([(c,k) for c,k in zip(sem,self.keys)],key=lambda x:(-x[0],x[1]));best=ranked[0][1];sv=sem[i];margin=sv-max(c for c,k in ranked if k!=top);f=np.concatenate([z,np.array([sv,margin,float(top==best),ranked[0][0],ranked[0][0]-ranked[1][0]],np.float32)])
  j=self.keys.index(best);ar=aligned[j];other=np.max(np.delete(aligned,j,axis=0),axis=0);sf=np.array([ranked[0][0],ranked[0][0]-ranked[1][0],float(best==top),float(scores[j]),float(scores[j]-max(scores[k] for k in range(len(scores)) if k!=j)),min(nt,8)/8,float(ar.mean()) if nt else 0.,float((ar-other).clip(0,1).sum())/max(nt,1)],np.float32)
  return top,z,nt,uni,f,best,sf
# Independent fixed synthetic subjects, with same-topic competitors and unsupported attributes.
FRESH=[('lighthouse','Lighthouse lens prisms should be cleaned with lint free cloth.','Lighthouse backup batteries require monthly voltage checks.','which cloth should clean the lens prisms','how often is backup battery voltage checked','lighthouse maintenance'),('snowmobile','Snowmobile track tension must be adjusted before trail use.','Snowmobile spark plugs should be inspected for deposits.','what needs tension adjustment before riding a trail','which plugs need inspection for deposits','snowmobile service'),('book press','Book press platen surfaces should be kept free of adhesive.','Book press spindle threads require periodic lubrication.','what surfaces must be free of adhesive','which threads need periodic oiling','book press maintenance'),('rain barrel','Rain barrel intake mesh should prevent mosquito entry.','Rain barrel overflow hose must discharge away from foundations.','which mesh prevents entry by mosquitoes','where must the overflow hose discharge','rain barrel upkeep'),('audio mixer','Audio mixer faders should be protected from dust.','Audio mixer power supply vents must remain clear.','what faders need dust protection','which supply vents should stay clear','audio mixer care'),('sailboat','Sailboat rudder pins require inspection for corrosion.','Sailboat sail stitching needs examination for fraying.','which pins should be checked for corrosion','what stitching must be examined for fraying','sailboat inspection'),('pottery wheel','Pottery wheel foot pedals must move smoothly.','Pottery wheel splash pans should be emptied after each session.','what pedals need smooth movement','when should the splash pan be emptied','pottery wheel care'),('accordion','Accordion bellows folds should be inspected for air leaks.','Accordion key guides must remain clean and dry.','what folds should be checked for air leaks','which key guides need to stay dry','accordion maintenance'),('grain silo','Grain silo aeration fans must operate before storage.','Grain silo ladder rungs need inspection for damage.','which fans operate before grain storage','what ladder parts need damage inspection','grain silo checks'),('bicycle trailer','Bicycle trailer hitch bolts require secure tightening.','Bicycle trailer wheel bearings must spin freely.','which bolts must be tightened securely','what bearings must spin without restriction','bicycle trailer maintenance'),('letterpress','Letterpress type blocks should be returned to their trays.','Letterpress rollers require cleaning before ink replacement.','where should the type blocks be returned','what needs cleaning before replacing ink','letterpress procedure'),('camp stove','Camp stove fuel seals should be inspected before ignition.','Camp stove burner ports should be cleared of debris.','which fuel seals are inspected before ignition','what ports need debris removal','camp stove upkeep')]
NEG=['what is the price of gold today','who won the league final','what is a black hole','when will a fictional film premiere','what is the weather on a distant planet','who won an imaginary election']+['what is the '+a+' of the '+t[0] for t in FRESH for a in ('purchase price','serial number','factory warranty','manufacturer address','insurance premium','shipping date','retail color','patent number')]
def decide(idx,q,fmt):
 top,z,n,u,f,best,sf=idx.features(q);w=load_file(str(ROOT/f'gate-{fmt}.safetensors'));c=load_file(str(ROOT/f'consensus-{fmt}.safetensors'));t=json.loads((ROOT/'baseline-benchmark.json').read_text())[fmt]['thresholds'];prob=float(v21.sigmoid(z@(w['weight'].astype(np.float32)*w.get('scale',1))+w['bias']).item());consensus=float(v21.sigmoid(f@(c['weight'].astype(np.float32)*c.get('scale',1))+c['bias']).item());ok=(n>=2 and u>=1 and prob>=t['base_probability'] and float(z[1])>=t['base_margin']) or (n>=2 and bool(f[-3]) and consensus>=t['consensus'] and float(f[-5])>=t['semantic'] and float(f[-4])>=t['semantic_margin']);return top if ok else None

def parity(a,b):
 assert a[0]==b[0] and a[2:4]==b[2:4] and a[5]==b[5]
 for i in (1,4,6):assert np.array_equal(a[i],b[i]),i

def bench(fmt):
 cal,final=prior.sets();docs,qs=p.make(FRESH,NEG);final['fresh24']=(docs,qs);results={};lat=[]
 for name,(ds,queries) in final.items():
  old=prior.Index(fmt,ds);new=Index(fmt,ds);pred=[]
  for i,(q,expected) in enumerate(queries):
   values={};times={}
   for label,idx in ([('old',old),('new',new)] if i%2==0 else [('new',new),('old',old)]):
    t=time.perf_counter_ns();values[label]=idx.features(q);times[label]=(time.perf_counter_ns()-t)/1e6
   parity(values['old'],values['new']);lat.append(times);pred.append((expected,decide(new,q,fmt)))
  results[name]={'positive_total':sum(k is not None for k,v in pred),'accepted_correct':sum(k is not None and k==v for k,v in pred),'negative_total':sum(k is None for k,v in pred),'negative_abstained':sum(k is None and v is None for k,v in pred),'accepted_wrong':sum(v is not None and v!=k for k,v in pred)}
 scale=[]
 for size in (12,24,64,128,256):
  ds=dict(list(docs.items())[:min(size,len(docs))]);ds.update({f'decoy-{i}':f'Invented reference {i} concerns decorative plaque engraving and packaging.' for i in range(size-len(ds))});queries=[q for q,k in qs[:24]];gc.collect();tracemalloc.start();t=time.perf_counter_ns();idx=Index(fmt,ds);build=(time.perf_counter_ns()-t)/1e6;current,peak=tracemalloc.get_traced_memory();tracemalloc.stop();old=prior.Index(fmt,ds);timings=[]
  for i,q in enumerate(queries):
   values={};ts={}
   for label,model in ([('old',old),('new',idx)] if i%2==0 else [('new',idx),('old',old)]):
    t=time.perf_counter_ns();values[label]=model.features(q);ts[label]=(time.perf_counter_ns()-t)/1e6
   parity(values['old'],values['new']);timings.append(ts)
  scale.append(dict(documents=size,index_build_ms=build,python_traced_current_bytes=current,python_traced_peak_bytes=peak,embedding_array_bytes=sum(a.nbytes+b.nbytes for a,b in idx.vectors.values()),old_median_ms=float(np.median([x['old'] for x in timings])),new_median_ms=float(np.median([x['new'] for x in timings]))))
 return dict(suites=results,paired_comparisons=len(lat),old_median_ms=float(np.median([x['old'] for x in lat])),new_median_ms=float(np.median([x['new'] for x in lat])),scale=scale)
if __name__=='__main__':
 report={f:bench(f) for f in ('fp32','int8')};(ROOT/'scale-benchmark.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
