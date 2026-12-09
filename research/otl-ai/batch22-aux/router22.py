"""Continued learned intent model; all evaluation families frozen before fitting."""
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import router17 as r,router18 as p,router20 as v20,router21 as prior,hybrid as h
ROOT=Path(__file__).resolve().parent
TOPICS=['ventilation ducts','solar arrays','metal gauges','crane inspection','surgical inventory','ferry permits','drainage valves','warehouse doors','optical filters','radiator hoses','safety seals','pottery glaze','piano strings','water pumps','soil samples','meter readings']
NUM=['six','eleven','twenty','thirty-five','fifty','sixty-three','seventy-seven','ninety-two','fourteen','twenty-nine','forty-one','eighty','fifty-five','sixty-nine','nineteen','thirteen']
EXTRA={
'calculate':['what quantity is {a} times {b}','how much would be left when {b} is lost from {a}','what is left if the amount {a} drops by {b}','what total do {a} and {b} give','how much do {a} multiplied by {b} make','find the numerical remainder after removing {b} from {a}','how many are left from {a} after losing {b}'],
'retrieve':['read the recorded text regarding {topic}','what does the stored document say concerning {topic}','show the material already written on {topic}','find the local reference for {topic}','give me the paragraph related to {topic}','what is actually recorded for {topic}','tell me what is in the source on {topic}'],
'greet':['hey my good friend','hello pleased to meet you again','good day dear colleague','hiya nice to have you here','greetings and a pleasant evening'],
'unsupported':['read the recorded text regarding {topic} aloud as a song','edit the stored document concerning {topic}','invent material about {topic}','send the local reference for {topic}','translate the paragraph related to {topic}','what are the live results of a vote about {topic}','what is the current market price of {topic}','run a script to modify {topic}','divide {a} by nothing','compute {a} over zero','evaluate {a} / 0','get {a} divided by 0','email someone the product of {a} and {b}','write a fictional story about {topic}']}
TEST={'calculate':['what total is produced when you multiply sixteen and five','how much stays after you lose seven out of sixty','what is the sum of 921 and 17','work out forty-two times six','find the amount remaining after deducting 51 from 500','add 320 to 818','what would 87 less 28 equal','how many is 19 multiplied by 31','double seventy-six','total the values 95 and 71','compute ninety-nine minus four','what number results from 3 times 93'],
'retrieve':['does the collection describe how to fit a chimney damper','bring me the saved note on ice rink resurfacing','locate the written instructions concerning violin bridge repair','cite the text about tram brake inspection','which entry covers the method for calibrating a barometer','read the existing source on loom maintenance','which document mentions the anchor chain interval','what does the stored guide specify about fruit grading','show me the paragraph dealing with dental instrument storage','point to a record of elevator cable tension','what is documented about fuel sample testing','find the saved specification of a microscope stage'],
'greet':['hello good to have you with us','a very fine afternoon to everyone','hey nice seeing you here','good morning my dear colleague','hi again old pal','nice to greet you today','good evening welcome back','a cordial greeting to all','howdy and hello','hi pleased to see you again','hello and a lovely evening','greetings nice to meet you here'],
'unsupported':['email the saved ice rink note to the manager','modify the stored violin bridge repair guidance','what are the current election totals for a fictional island','calculate 92 over zero','create a painting about tram brakes','write a new barometer calibration manual','send the anchor chain interval to a contractor','make up a fruit grading citation','translate the dental storage document','purchase a microscope stage','book an elevator inspection','execute a shell command to delete fuel samples']}
def dataset():
 rows=list(prior.dataset())
 for k,templates in EXTRA.items():
  for j,t in enumerate(templates):
   for i,topic in enumerate(TOPICS):rows.append((r.norm(t.format(a=NUM[i],b=NUM[(i+j+3)%len(NUM)],topic=topic)),r.LABELS.index(k)))
 return sorted(set(rows))
def fit(out,steps=720,resume=False):
 rows=dataset();x=np.stack([r.feat(s) for s,k in rows]);y=np.eye(4,dtype=np.float32)[[k for s,k in rows]];base=load_file(str(ROOT/'batch21-state.safetensors'));finger=hashlib.sha256(json.dumps([rows,hashlib.sha256((ROOT/'batch21-state.safetensors').read_bytes()).hexdigest(),'router22-v1']).encode()).hexdigest();state=out/'router-state.safetensors'
 if resume:
  z=load_file(str(state));assert bytes(z['fingerprint']).decode()==finger;w,b,start=z['weight'],z['bias'],int(z['step'][0])
 else:w,b,start=base['weight'].copy(),base['bias'].copy(),int(base['step'][0])
 if not 480<=start<=steps<=2000:raise ValueError('invalid steps')
 counts=np.bincount(y.argmax(1));sw=(len(y)/(4*counts[y.argmax(1)])).astype(np.float32)
 for _ in range(start,steps):
  err=(h.softmax(x@w+b)-y)*sw[:,None]/len(y);w-=.5*(x.T@err+.002*(w-base['weight']));b-=.5*err.sum(0)
 r.atomic(state,{'weight':w,'bias':b,'step':np.array([steps],np.int64),'fingerprint':np.frombuffer(finger.encode(),np.uint8).copy()});r.atomic(out/'router-fp32.safetensors',{'weight':w,'bias':b});scale=np.maximum(abs(w).max(0)/127,1e-8).astype(np.float32);r.atomic(out/'router-int8.safetensors',{'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':scale,'bias':b})
 return len(rows)
def evaluate():
 import challenge_v16 as c,hybrid_v16 as v16
 known=[(s,'unsupported' if k=='abstain' else k) for k,s,w in c.CASES if v16.normalize(s) not in {v16.normalize(x) for x,_ in v16.corpus()}];assert not {s for s,k in dataset()}&{r.norm(s) for s,k in r.examples(TEST)};sets={'strict45':known,'batch17':r.examples(r.TEST),'batch18':r.examples(p.TEST),'batch20':r.examples(v20.TEST),'batch21':r.examples(prior.TEST),'fresh22':r.examples(TEST)};out={}
 for fmt in ('fp32','int8'):
  for label,prefix in [('21','batch21'),('22','router')]:
   model=r.Router(ROOT/f'{prefix}-{fmt}.safetensors');out[f'{label}-{fmt}']={k:r.evaluate(model,v) for k,v in sets.items()}
 return out
if __name__=='__main__':
 print('training rows',fit(ROOT));report=evaluate();(ROOT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
 for k,v in report.items():print(k,{n:(a['correct'],a['scores']['unsupported']) for n,a in v.items()})
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);fit(d,553);fit(d,720,True)
  for f in ('router-fp32.safetensors','router-int8.safetensors','router-state.safetensors'):assert (d/f).read_bytes()==(ROOT/f).read_bytes(),f
 print('recovery byte-identical')
