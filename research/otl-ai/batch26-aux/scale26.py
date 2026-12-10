"""Larger held-out synthetic corpora with real-language distractor passages."""
import json,time,statistics
from pathlib import Path
import rank25 as r
import rank24 as old
ROOT=Path(__file__).resolve().parent
DOMAINS=[('observatory','The observatory dome bearings require annual lubrication to prevent binding during rotation.','Observatory telescope mirrors should be cleaned only using the approved optical solution.','when should the rotating dome bearings be lubricated','what solution is approved for cleaning telescope mirrors'),('printing workshop','Printing workshop drying racks must stay level until coated sheets have cured.','Printing workshop rollers are inspected for ink buildup before each shift.','what must stay level while coated sheets cure','when should rollers be inspected for ink buildup'),('marina','Marina mooring cleats are inspected for loose mounting bolts every month.','Marina electrical shore connections must be disconnected during cable replacement.','how often are loose mooring bolts checked','what connections must be disconnected before replacing cables'),('archive vault','Archive vault humidity sensors are calibrated against a certified reference every quarter.','Archive vault access is recorded in a signed visitor register at entry.','how often are humidity sensors calibrated','where is access recorded for visitors'),('ceramic studio','Ceramic studio kiln thermocouples are replaced when readings drift beyond tolerance.','Ceramic studio glaze containers must be labeled with the mixing date.','when are thermocouples replaced','what date must be written on glaze containers'),('rail depot','Rail depot brake inspection sheets must be signed by the assigned technician.','Rail depot signal lamps are checked for visibility during the evening inspection.','who signs brake inspection sheets','when is signal lamp visibility checked'),('textile mill','Textile mill loom belts should be checked for fraying before startup.','Textile mill dye bath temperature is recorded at the beginning of each batch.','what belts should be checked before startup','when is dye bath temperature recorded'),('orchard','Orchard irrigation filters are flushed after heavy rainfall to remove sediment.','Orchard pruning tools are disinfected between individual trees.','when are irrigation filters flushed to remove sediment','when should pruning tools be disinfected')]
DISTRACTORS=[('training','New staff attend a supervised orientation. The session covers storage arrangements, equipment sign-out and reporting damaged supplies.'),('inventory','Inventory counts are reconciled against the receiving register. Discrepancies are recorded in the stock ledger for review.'),('cleaning','Common surfaces are wiped with a suitable cloth after use. Cleaning supplies are stored in the designated cabinet.'),('scheduling','The coordinator publishes a weekly work schedule. Changes to shifts must be communicated to the supervisor.'),('shipping','Outgoing parcels are weighed and labeled at the dispatch desk. A shipment reference is saved in the tracking register.'),('safety','Emergency exits must remain unobstructed. Staff report damaged signage to the facilities coordinator.')]
NEG=['what is the live price of a stock','who won a fictional election','explain how a black hole forms','forecast tomorrow’s lottery result']
def corpus(size):
 docs={};qs=[]
 for i,(topic,a,b,q1,q2) in enumerate(DOMAINS):
  docs[f'{i}-a']=a;docs[f'{i}-b']=b;qs.extend([(q1,f'{i}-a'),(q2,f'{i}-b'),(topic+' maintenance',None)])
  qs.extend([('what is the '+field+' of the '+topic,None) for field in ('retail price','manufacturer warranty','serial number','insurance cost','patent number')])
 for i in range(size-len(docs)):
  topic=DOMAINS[i%len(DOMAINS)][0];label,body=DISTRACTORS[(i//len(DOMAINS))%len(DISTRACTORS)];docs[f'decoy-{i}']=f'{topic.title()} {label} reference {i+1}. '+body+' The supervisor retains the record in the department folder.'
 return docs,qs+[(q,None) for q in NEG]
def run():
 out={}
 for fmt in ('fp32','int8'):
  results=[]
  for size in (64,128,256):
   docs,rows=corpus(size);t=time.perf_counter_ns();idx=r.Index(fmt,docs);build=(time.perf_counter_ns()-t)/1e6;ref=old.Index(fmt,docs);rr=[]
   for q,k in rows:
    t=time.perf_counter_ns();pred=idx.decide(q);ms=(time.perf_counter_ns()-t)/1e6;assert pred==old.decide(ref,q,fmt);old.parity(ref.features(q),idx.features(q));rr.append(dict(query=q,expected=k,prediction=pred,ms=ms))
   results.append(dict(documents=size,build_ms=build,median_ms=statistics.median(x['ms'] for x in rr),accepted_correct=sum(x['expected'] is not None and x['expected']==x['prediction'] for x in rr),positive_total=sum(x['expected'] is not None for x in rr),negative_rejected=sum(x['expected'] is None and x['prediction'] is None for x in rr),negative_total=sum(x['expected'] is None for x in rr),wrong_accepted=sum(x['prediction'] is not None and x['prediction']!=x['expected'] for x in rr),results=rr))
  out[fmt]=results
 (ROOT/'scale26.json').write_text(json.dumps(out,indent=2)+'\n');print({f:[{k:v for k,v in row.items() if k!='results'} for row in rows] for f,rows in out.items()})
if __name__=='__main__':run()
