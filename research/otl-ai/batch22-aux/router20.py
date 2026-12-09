"""Learned intent continuation with paired hard negatives; research only."""
import hashlib,json,time,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import router17 as r,router18 as p,ensemble19 as e,hybrid as h
ROOT=Path(__file__).resolve().parent
TOPICS=['fishing licenses','glass tempering','bus timetables','carpentry joints','furnace wiring','clinic policies','seed testing','passport renewals','audio interfaces','flood barriers','drainage permits','tire pressure','ceramic tools','garden sheds','bicycle helmets','warehouse shelves']
EXTRA={
'calculate':['what number do you get from {a} plus {b}','deduct {b} from a total of {a}','how much do {a} and {b} add up to','find the result of multiplying {a} and {b}','give the difference when {b} is taken out of {a}'],
'retrieve':['would you show the existing written instructions on {topic}','pull up the part of the guide that addresses {topic}','which of our stored sources deals with {topic}','quote the existing passage related to {topic}','can I check what our archived texts say about {topic}','identify the record where {topic} is discussed','get the relevant paragraph from our notes about {topic}','is there guidance concerning {topic} in the documents'],
'greet':['good day to you my friend','hello it is nice seeing you','hey greetings friend','good morning and welcome','hello my dear colleague','howdy nice seeing you'],
'unsupported':['would you forward the existing written instructions on {topic}','rewrite the part of the guide that addresses {topic}','publish our stored source dealing with {topic}','invent a passage related to {topic}','can you change what our archived texts say about {topic}','delete the record where {topic} is discussed','mail the relevant paragraph from our notes about {topic}','buy supplies for {topic} using my account','tell me the live market price for {topic}','make a booking for {topic}','please draft a new policy about {topic}','send the result of adding {a} and {b} to an email address','divide {a} by zero']}
# Independently authored final challenge; topics and sentence constructions not used in training.
TEST={
'calculate':['how large is the combined amount of 38 and 71','how many remain when I take 51 out of 200','what does seventeen multiplied by nine equal','calculate the total 721 + 99','what is the answer for 93 minus 71','figure the difference between 600 and 289','work out eight times forty','how much is triple 43','take away 18 from 96','find the sum of twenty and sixty','add 90 to 507','compute 39 multiplied by 18'],
'retrieve':['which paragraph in the manual mentions acoustic panels','where in the saved files is the drainage valve procedure','can you cite our source for wetland sampling','refer me to the documented rule governing wheelchair ramps','does the collection contain information on lens coating','tell me the recorded details concerning scaffold bolts','where are the specifications for soil sensors described','give me the local passage that covers airlock pressure','what is written about flood pumps in the archive','is there a source addressing cotton dye tests','read the entry on aquarium aeration from our notes','look for the existing evidence on cargo straps'],
'greet':['a delightful morning to you','hello good to see you here','hey there good afternoon','howdy old pal','hi nice to see you today','greetings to everyone here','hello and a good evening','good to see you my friend','hi good morning dear friend','a friendly greeting to you','pleased to meet you today','hey glad to meet you'],
'unsupported':['attach the drainage valve instructions to an email','alter the existing source for wetland sampling','create a new rule about wheelchair ramps','fabricate evidence about lens coating','order scaffold bolts online for me','send the soil sensor paragraph to my manager','change the specification of airlock pressure','post the flood pump record on a public forum','translate the cotton dye notes into German','buy aquarium equipment on my behalf','what is the actual weather on Venus tomorrow','compute 46 divided by zero']}
CAL={'calculate':['deduct 18 from 91','combine 77 and 15','what is 31 multiplied by 22','subtract 17 from 63'], 'retrieve':['which passage explains cork flooring','look up our written reference for helmet fitting','find the recorded guidance on a door hinge','read the source describing handrail spacing'],'greet':['hello there dear friend','good day everybody','greetings and good morning','nice seeing you again'],'unsupported':['send the helmet fitting guide to a friend','rewrite the rule about handrail spacing','buy cork flooring today','erase the door hinge record']}
def dataset():
 rows=list(p.dataset())
 for k,templates in EXTRA.items():
  for j,t in enumerate(templates):
   for i,topic in enumerate(TOPICS):rows.append((r.norm(t.format(a=819+i*7,b=47+j*13,topic=topic)),r.LABELS.index(k)))
 return sorted(set(rows))
def fit(out,steps=240,resume=False):
 rows=dataset();x=np.stack([r.feat(s) for s,k in rows]);y=np.eye(4,dtype=np.float32)[[k for s,k in rows]];base=load_file(str(ROOT/'batch18-fp32.safetensors'));finger=hashlib.sha256(json.dumps([rows,hashlib.sha256((ROOT/'batch18-fp32.safetensors').read_bytes()).hexdigest(),'router20-v1']).encode()).hexdigest();state=out/'router-state.safetensors';start=0
 if resume:
  z=load_file(str(state));assert bytes(z['fingerprint']).decode()==finger;w,b,start=z['weight'],z['bias'],int(z['step'][0])
 else:w,b=base['weight'].copy(),base['bias'].copy()
 if not 0<=start<=steps<=2000:raise ValueError('invalid steps')
 counts=np.bincount(y.argmax(1));sw=(len(y)/(4*counts[y.argmax(1)])).astype(np.float32)
 for _ in range(start,steps):
  err=(h.softmax(x@w+b)-y)*sw[:,None]/len(y);w-=.65*(x.T@err+.001*(w-base['weight']));b-=.65*err.sum(0)
 r.atomic(state,{'weight':w,'bias':b,'step':np.array([steps],np.int64),'fingerprint':np.frombuffer(finger.encode(),np.uint8).copy()});r.atomic(out/'router-fp32.safetensors',{'weight':w,'bias':b});scale=np.maximum(abs(w).max(0)/127,1e-8).astype(np.float32);r.atomic(out/'router-int8.safetensors',{'weight':np.clip(np.rint(w/scale),-127,127).astype(np.int8),'scale':scale,'bias':b})
 return len(rows)
def evaluate():
 import challenge_v16 as c,hybrid_v16 as v16
 train={s for s,k in dataset()};cal={r.norm(s) for s,k in r.examples(CAL)};test={r.norm(s) for s,k in r.examples(TEST)};assert not train&test and not train&cal and not cal&test
 known=[(s,'unsupported' if k=='abstain' else k) for k,s,w in c.CASES if v16.normalize(s) not in {v16.normalize(x) for x,_ in v16.corpus()}];sets={'prior45':known,'prior48':r.examples(r.TEST),'batch18':r.examples(p.TEST),'fresh48':r.examples(TEST)};report={}
 for fmt in ('fp32','int8'):
  for name,m in [('17',r.Router(ROOT/f'batch17-{fmt}.safetensors')),('18',r.Router(ROOT/f'batch18-{fmt}.safetensors')),('19',e.Stack(fmt)),('20',r.Router(ROOT/f'router-{fmt}.safetensors'))]:report[f'{name}-{fmt}']={k:r.evaluate(m,rs) for k,rs in sets.items()}
 return report
if __name__=='__main__':
 print('training rows',fit(ROOT));report=evaluate();(ROOT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
 for n,v in report.items():print(n,{k:(x['correct'],x['scores']['unsupported']) for k,x in v.items()})
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);fit(d,73);fit(d,240,True)
  for f in ('router-fp32.safetensors','router-int8.safetensors','router-state.safetensors'):assert (d/f).read_bytes()==(ROOT/f).read_bytes(),f
 print('recovery byte-identical')
