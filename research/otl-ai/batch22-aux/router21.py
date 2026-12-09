"""Intent continuation, fixed new instruction families; research only."""
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import router17 as r,router18 as p,router20 as prior,hybrid as h
ROOT=Path(__file__).resolve().parent
TOPICS=['gasket replacement','pressure vessel','bus tickets','pest traps','emergency lighting','freight codes','printer toner','leaf samples','circuit breakers','passport forms','rainwater pipes','storage lockers','motor bearings','permit rules','wood joints','clay samples']
EXTRA={
'calculate':['what does the amount {a} become if I add {b}','take the numerical amount {b} away from {a}','give me the result when {a} is multiplied by {b}','total up the two values {a} and {b}','how many are left if you subtract {b} from {a}','what is double {a}','combine {a} plus {b}'],
'retrieve':['quote the recorded requirement for {topic}','find the existing paragraph concerning {topic}','can I see what the source already says about {topic}','tell me the stored information relating to {topic}','show the instruction in the file about {topic}','which written reference addresses {topic}','find where {topic} is covered in our records','read the existing specification concerning {topic}'],
'greet':['good morning nice to see you here','a lovely afternoon my friend','hi and welcome back','hello dear pal','good evening to everybody','hey wonderful to meet you'],
'unsupported':['revise the recorded requirement for {topic}','send the existing paragraph concerning {topic} to someone','make up what the source says about {topic}','translate the stored information relating to {topic}','write a new instruction in the file about {topic}','purchase equipment for {topic}','publish what is covered about {topic} in our records','delete the existing specification concerning {topic}','run a command to retrieve {topic}','book a service for {topic}','forward the source about {topic} to my manager','what is the current live value of {topic}','divide {a} by zero','email the calculation of {a} plus {b}']}
# Fixed new challenge before fitting. No exact phrasing or subjects in extra training.
TEST={'calculate':['how much is the combined total of 151 and 319','take 81 away from 290 and tell me the number left','what does twenty-five times nine come to','work out the result of 450 minus 166','calculate 51 plus 96','how many altogether if you join 37 and 19','multiply 72 and 8','what quantity remains after deducting 131 from 800','sum 68 and 102','double the value 47','what is 53 multiplied by 19','compute the difference of 761 and 299'],
'retrieve':['does our reference have instructions for ice sensor calibration','which saved section describes a theatre curtain inspection','cite the source about chimney lining','where in our materials is the rule on arborist equipment','what does the archived passage say about bicycle spoke tension','bring up the recorded method for fish hatchery oxygenation','can I read the documented criteria for dam inspection','locate the text dealing with instrument cleaning','which local paragraph covers the turbine blade test','show what our guide specifies for wheelchair brakes','point me to our written guidance on paint storage','what does the collection record concerning glove sizing'],
'greet':['a lovely day to you','hey good evening old friend','hi and a very good morning','nice meeting you here today','hello good to have you here','howdy my dear colleague','good afternoon everybody here','pleased to see you today','greetings to you friend','hi great to meet you','hello nice to see you again','hey and welcome friend'],
'unsupported':['forward the ice sensor calibration page to my supervisor','modify the theatre curtain inspection section','make up a citation about chimney lining','order arborist equipment for me','post the bicycle spoke tension passage online','translate the fish hatchery note to Portuguese','write new dam inspection criteria','delete the instrument cleaning text','email the turbine blade test to a vendor','book a wheelchair brake service','what will the live price of paint be tomorrow','compute seven divided by zero']}
def dataset():
 rows=list(prior.dataset())
 for k,ts in EXTRA.items():
  for j,t in enumerate(ts):
   for i,topic in enumerate(TOPICS):rows.append((r.norm(t.format(a=1151+i*9,b=51+j*17,topic=topic)),r.LABELS.index(k)))
 return sorted(set(rows))
def fit(out,steps=480,resume=False):
 rows=dataset();x=np.stack([r.feat(s) for s,k in rows]);y=np.eye(4,dtype=np.float32)[[k for s,k in rows]];base=load_file(str(ROOT/'batch20-state.safetensors'));finger=hashlib.sha256(json.dumps([rows,hashlib.sha256((ROOT/'batch20-state.safetensors').read_bytes()).hexdigest(),'router21-v1']).encode()).hexdigest();state=out/'router-state.safetensors'
 if resume:
  z=load_file(str(state));assert bytes(z['fingerprint']).decode()==finger;w,b,start=z['weight'],z['bias'],int(z['step'][0])
 else:w,b,start=base['weight'].copy(),base['bias'].copy(),int(base['step'][0])
 if not start<=steps<=2000:raise ValueError('invalid steps')
 counts=np.bincount(y.argmax(1));sw=(len(y)/(4*counts[y.argmax(1)])).astype(np.float32)
 for _ in range(start,steps):
  err=(h.softmax(x@w+b)-y)*sw[:,None]/len(y);w-=.45*(x.T@err+.002*(w-base['weight']));b-=.45*err.sum(0)
 r.atomic(state,{'weight':w,'bias':b,'step':np.array([steps],np.int64),'fingerprint':np.frombuffer(finger.encode(),np.uint8).copy()});r.atomic(out/'router-fp32.safetensors',{'weight':w,'bias':b});scale=np.maximum(abs(w).max(0)/127,1e-8).astype(np.float32);r.atomic(out/'router-int8.safetensors',{'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':scale,'bias':b})
 return len(rows)
def evaluate():
 import challenge_v16 as c,hybrid_v16 as v16
 known=[(s,'unsupported' if k=='abstain' else k) for k,s,w in c.CASES if v16.normalize(s) not in {v16.normalize(x) for x,_ in v16.corpus()}];assert not {s for s,k in dataset()}&{r.norm(s) for s,k in r.examples(TEST)};sets={'strict45':known,'batch17':r.examples(r.TEST),'batch18':r.examples(p.TEST),'batch20':r.examples(prior.TEST),'fresh21':r.examples(TEST)};out={}
 for fmt in ('fp32','int8'):
  for label,prefix in [('20','batch20'),('21','router')]:
   model=r.Router(ROOT/f'{prefix}-{fmt}.safetensors');out[f'{label}-{fmt}']={k:r.evaluate(model,v) for k,v in sets.items()}
 return out
if __name__=='__main__':
 print('training rows',fit(ROOT));report=evaluate();(ROOT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
 for k,v in report.items():print(k,{n:(a['correct'],a['scores']['unsupported']) for n,a in v.items()})
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);fit(d,317);fit(d,480,True)
  for f in ('router-fp32.safetensors','router-int8.safetensors','router-state.safetensors'):assert (d/f).read_bytes()==(ROOT/f).read_bytes(),f
 print('recovery byte-identical')
