"""Continued rescue classifier: separate train, calibration and hard-negative domains."""
import json,hashlib,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
import rank27 as prev,rank24 as p24,scale26 as p26
ROOT=Path(__file__).resolve().parent
p=prev.p;s=prev.s
TRAIN=[('clock shop','Clock shop escapements are cleaned with a fine brush.','Clock shop pendulum rods are checked for deformation.','which brush cleans escapements','what rods need checking for deformation','clock shop maintenance'),('boat shed','Boat shed roof gutters require cleaning in autumn.','Boat shed winch cables must be inspected for fraying.','when must gutters be cleaned','which winch cables need checking for fraying','boat shed maintenance'),('photography lab','Photography lab film tanks need rinsing after processing.','Photography lab enlarger lenses require dry dusting.','what tanks need rinsing after processing','what lenses require dry dusting','photography lab care')]
CAL=[('pipe organ','Pipe organ reservoirs must be examined for air leaks.','Pipe organ keys are cleaned with a slightly damp cloth.','which reservoirs need leak examination','what cloth is recommended for cleaning keys','pipe organ service'),('wood lathe','Wood lathe tool rests must be locked before turning.','Wood lathe bearings require grease at the stated interval.','what must be locked before turning','which bearings need grease','wood lathe maintenance')]
TEST=[('planetarium','Planetarium projector lens mounts are checked for loosened screws during the monthly inspection.','Planetarium seat hinges must be lubricated when they squeak.','when are projector lens mounts checked for loosened screws','what needs lubrication when it squeaks','planetarium upkeep'),('bakery','Bakery dough mixer paddles are sanitized at the end of every shift.','Bakery oven door gaskets must be examined for cracks before heating.','when should dough mixer paddles be sanitized','which gaskets are inspected for cracks before heating','bakery equipment'),('weather station','Weather station rain gauges must be cleared of leaves after storms.','Weather station anemometer cups are checked for free rotation.','when should rain gauges be cleared of leaves','what cups need checking for unrestricted rotation','weather station maintenance'),('glass workshop','Glass workshop cutting wheels are replaced when their edges chip.','Glass workshop polishing pads must remain free of abrasive grit.','when should cutting wheels be replaced','what pads must stay free of abrasive grit','glass workshop servicing'),('music archive','Music archive master tapes are stored upright in labeled cases.','Music archive playback heads are cleaned before transfers.','how should master tapes be stored','when are playback heads cleaned','music archive procedures'),('water treatment','Water treatment sampling bottles are rinsed with the specified solution before collection.','Water treatment pressure valves must be checked for leakage each week.','what bottles are rinsed before collecting samples','how often are pressure valves checked for leakage','water treatment maintenance'),('telescope factory','Telescope factory focusing screws require lubrication during assembly.','Telescope factory mirror supports must be measured for alignment.','when should focusing screws be lubricated','which supports must be measured for alignment','telescope factory service'),('carpet mill','Carpet mill tufting needles must be checked for bent tips.','Carpet mill backing rollers need cleaning before adhesive changes.','which needles need checking for bent tips','when should backing rollers be cleaned','carpet mill upkeep')]
def corpus(items,hard=False):
 docs,qs=p.make(items,[])
 for topic,a,b,q1,q2,amb in items:
  qs.extend([('what is the '+attribute+' for '+topic,None) for attribute in ('serial number','purchase price','warranty expiration','manufacturer name')])
  if hard:
   qs.extend([(q1+' and its exact replacement cost',None),(q2+' and the factory part number',None)])
 return docs,qs

def fit(out=ROOT,steps=1100,resume=False):
 docs={g[0]:g[2] for g in s.GROUPS};qs=[(q,g[0]) for g in s.GROUPS for q in g[1]]+[(q,None) for q in prev.prior.v21.NEG];ds,rs=p.make(p.TRAIN,p.NEG);td,tq=corpus(TRAIN,True)
 data=prev.rows('fp32',docs,qs)+prev.rows('fp32',ds,rs)+prev.rows('fp32',td,tq);x=np.stack([r[4] for r in data]);y=np.array([r[1]==r[2] for r in data],np.float32);d=load_file(str(ROOT/'rescue27-fp32.safetensors'));w=d['weight'].copy();b=d['bias'].copy();start=800;finger=hashlib.sha256(json.dumps([TRAIN,800,hashlib.sha256((ROOT/'rescue27-fp32.safetensors').read_bytes()).hexdigest(),'rank28-v1']).encode()).hexdigest();sw=np.where(y>0,.5/y.mean(),.5/(1-y.mean())).astype(np.float32)
 if resume:
  state=load_file(str(out/'rescue28-state.safetensors'));assert bytes(state['fingerprint']).decode()==finger;w,b,start=state['weight'],state['bias'],int(state['step'][0])
 for _ in range(start,steps):
  e=(prev.prior.v21.sigmoid(x@w+b)-y)*sw/len(y);w-=.15*(x.T@e+.004*(w-d['weight']));b-=.15*e.sum()
 save_file({'weight':w,'bias':b},str(out/'rescue28-fp32.safetensors'));scale=max(float(abs(w).max())/127,1e-8);save_file({'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':np.array([scale],np.float32),'bias':b},str(out/'rescue28-int8.safetensors'));save_file({'weight':w,'bias':b,'step':np.array([steps],np.int64),'fingerprint':np.frombuffer(finger.encode(),np.uint8).copy()},str(out/'rescue28-state.safetensors'))

def evaluate(fmt):
 cal,sets=prev.prior.sets();sets['fresh24']=p.make(p24.FRESH,p24.NEG);sets['fresh28']=corpus(TEST,True);sets.update({f'large{size}':p26.corpus(size) for size in (64,128,256)});cal+= [corpus(CAL,True)];original=json.loads((ROOT/'benchmark27.json').read_text())[fmt]['threshold'];params=[]
 for n in (27,28):
  d=load_file(str(ROOT/f'rescue{n}-{fmt}.safetensors'));params.append((d['weight'].astype(np.float32)*d.get('scale',1),d['bias']))
 def prob(x,n):w,b=params[n];return float(prev.prior.v21.sigmoid(x@w+b).item())
 cc=[r for ds,qs in cal for r in prev.rows(fmt,ds,qs)];t=float(np.nextafter(np.float32(max(prob(r[4],1) for r in cc if r[1]!=r[2])),np.float32(np.inf)))
 def score(ds,qs):
  result=[]
  for q,k,best,base,x in prev.rows(fmt,ds,qs):
   a=base or (best if prob(x,0)>=original and x[-2] else None);b=base or (best if prob(x,1)>=t and x[-2] else None);result.append(dict(query=q,expected=k,prior=a,prediction=b,baseline=base,probability=prob(x,1)))
  return dict(positive_total=sum(r['expected'] is not None for r in result),prior_correct=sum(r['expected'] is not None and r['prior']==r['expected'] for r in result),accepted_correct=sum(r['expected'] is not None and r['prediction']==r['expected'] for r in result),prior_wrong=sum(r['prior'] is not None and r['prior']!=r['expected'] for r in result),wrong_accepted=sum(r['prediction'] is not None and r['prediction']!=r['expected'] for r in result),negative_total=sum(r['expected'] is None for r in result),negative_rejected=sum(r['expected'] is None and r['prediction'] is None for r in result),results=result)
 return {'threshold':t,'suites':{k:score(ds,qs) for k,(ds,qs) in sets.items()}}
if __name__=='__main__':
 fit();report={f:evaluate(f) for f in ('fp32','int8')};(ROOT/'benchmark28.json').write_text(json.dumps(report,indent=2)+'\n')
 for f,v in report.items():print(f,{k:{a:b for a,b in z.items() if a!='results'} for k,z in v['suites'].items()})
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);fit(d,911);fit(d,1100,True)
  for n in ('fp32','int8','state'):assert (d/f'rescue28-{n}.safetensors').read_bytes()==(ROOT/f'rescue28-{n}.safetensors').read_bytes()
 print('Recovery exact')
