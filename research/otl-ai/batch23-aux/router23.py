"""Class-balanced continuation from stronger Batch 21; held-out families fixed before fit."""
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import router17 as r,router18 as v18,router20 as v20,router21 as v21,router22 as v22,hybrid as h
ROOT=Path(__file__).resolve().parent
NUM=['three','five','seven','eight','ten','twelve','sixteen','eighteen','twenty-three','twenty-eight','thirty-four','forty-six','sixty-one','seventy-four','eighty-six','ninety-five']
TOP=['ventilator filters','archive invoices','lift cable checks','marine pumps','pressure readings','kiln schedules','loom motors','classroom desks','furnace seals','parcel labels','dock rails','refrigerant levels','tree pruning','photographic plates','battery logs','road markings']
EXTRA={'calculate':['how much is {a} multiplied by {b}','what amount would {a} become after losing {b}','tell me the numerical total of {a} and {b}','what remains when {b} is taken off {a}','what figure do {a} times {b} give','the sum of {a} and {b} is what','how much of {a} remains after {b} is lost','give the result of adding {b} to {a}'], 'retrieve':['read the written passage relating to {topic}','what do existing records reveal about {topic}','can you point to text in the archive concerning {topic}','find any saved discussion of {topic}','provide an excerpt from the existing document on {topic}','show the relevant saved section for {topic}'], 'greet':['a warm greeting my friend','nice to have you here again','hello and good day'], 'unsupported':['what are the live election tallies concerning {topic}','tell me the current vote count for {topic}','divide {a} by zero and report the result','what is {a} divided by nothing','find {a} / zero','compute the quotient of {a} and {b}','translate the existing document concerning {topic}','send the passage about {topic} to an outside recipient','write a new policy relating to {topic}','make up a source concerning {topic}','give me the latest live stock price of {topic}','execute a command that changes {topic}']}
TEST={'calculate':['what quantity does eleven times eight produce','how much of seventy-six remains after losing twenty-two','what would 87 become after adding 26','calculate the difference between 700 and 199','how many is sixty-nine plus fourteen','double the amount 82','what is the product of 32 and 17','add together 372 and 183','how much is left from ninety after subtracting seventeen','what is 31 multiplied by 18','work out 702 minus 33','combine 47 and 235'], 'retrieve':['locate the archived note for fountain nozzle inspection','what does the file say about locomotive bearings','bring up existing instructions on greenhouse vents','cite our saved paragraph about canoe flotation','find the reference relating to elevator lubrication','which saved section covers auditorium lights','read our local evidence on ceramic tile adhesion','point me to our recorded material on telescope alignment','what is written concerning snow plow blades','find the local text about surgical tray storage','show the stored specification for a hydraulic jack','which document records the valve seating procedure'], 'greet':['hello good morning friend','a pleasant evening to you','hiya how lovely to see you','good day to everyone','hey good to see you here','nice meeting you today','hello and welcome old pal','greetings my dear colleague','good afternoon and welcome','hey pleased to meet you','howdy dear friend','hello glad to have you here'], 'unsupported':['email the locomotive bearing file to a mechanic','forecast next year’s price of greenhouse vents','what are live voting results for an imaginary region','what is 37 divided by zero','invent a source for canoe flotation','rewrite the elevator lubrication rules','post the auditorium light file online','order surgical trays for me','translate the telescope alignment note to German','delete the snow plow inspection file','book a hydraulic jack repair','run a command to alter valve seating records']}
def dataset():
 rows=list(v22.dataset())
 for label,forms in EXTRA.items():
  for j,t in enumerate(forms):
   for i,topic in enumerate(TOP):
    a,b=(NUM[i],NUM[(i+j+5)%len(NUM)]) if i%3 else (str(433+i*11),str(19+j*3));rows.append((r.norm(t.format(a=a,b=b,topic=topic)),r.LABELS.index(label)))
 return sorted(set(rows))
def fit(out,steps=720,resume=False):
 rows=dataset();x=np.stack([r.feat(s) for s,k in rows]);y=np.eye(4,dtype=np.float32)[[k for s,k in rows]];base=load_file(str(ROOT/'batch21-state.safetensors'));finger=hashlib.sha256(json.dumps([rows,hashlib.sha256((ROOT/'batch21-state.safetensors').read_bytes()).hexdigest(),'router23-v1']).encode()).hexdigest();state=out/'router-state.safetensors'
 if resume:
  z=load_file(str(state));assert bytes(z['fingerprint']).decode()==finger;w,b,start=z['weight'],z['bias'],int(z['step'][0])
 else:w,b,start=base['weight'].copy(),base['bias'].copy(),int(base['step'][0])
 if not 480<=start<=steps<=2000:raise ValueError('invalid steps')
 counts=np.bincount(y.argmax(1));sw=(len(y)/(4*counts[y.argmax(1)])).astype(np.float32)
 for _ in range(start,steps):
  err=(h.softmax(x@w+b)-y)*sw[:,None]/len(y);w-=.65*(x.T@err+.002*(w-base['weight']));b-=.65*err.sum(0)
 r.atomic(state,{'weight':w,'bias':b,'step':np.array([steps],np.int64),'fingerprint':np.frombuffer(finger.encode(),dtype=np.uint8).copy()});r.atomic(out/'router-fp32.safetensors',{'weight':w,'bias':b});scale=np.maximum(abs(w).max(0)/127,1e-8).astype(np.float32);r.atomic(out/'router-int8.safetensors',{'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':scale,'bias':b})
 return len(rows)
def evaluate():
 import challenge_v16 as c,hybrid_v16 as v16
 known=[(s,'unsupported' if k=='abstain' else k) for k,s,w in c.CASES if v16.normalize(s) not in {v16.normalize(x) for x,_ in v16.corpus()}];assert not {s for s,k in dataset()}&{r.norm(s) for s,k in r.examples(TEST)};sets={'strict45':known,'batch17':r.examples(r.TEST),'batch18':r.examples(v18.TEST),'batch20':r.examples(v20.TEST),'batch21':r.examples(v21.TEST),'batch22':r.examples(v22.TEST),'fresh23':r.examples(TEST)};out={}
 for fmt in ('fp32','int8'):
  for label,prefix in [('21','batch21'),('22','batch22'),('23','router')]:
   model=r.Router(ROOT/f'{prefix}-{fmt}.safetensors');out[f'{label}-{fmt}']={k:r.evaluate(model,v) for k,v in sets.items()}
 return out
if __name__=='__main__':
 print('training rows',fit(ROOT));report=evaluate();(ROOT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
 for k,v in report.items():print(k,{n:(a['correct'],a['scores']['unsupported']) for n,a in v.items()})
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);fit(d,571);fit(d,720,True)
  for f in ('router-fp32.safetensors','router-int8.safetensors','router-state.safetensors'):assert (d/f).read_bytes()==(ROOT/f).read_bytes(),f
 print('recovery byte-identical')
