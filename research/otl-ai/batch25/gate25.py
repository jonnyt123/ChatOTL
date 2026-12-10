"""Learned independent evidence gate, no modification of Batch23 decoder."""
import hashlib,json,random,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
import factcopy23 as base
import factcopy24f as synth
ROOT=Path(__file__).resolve().parent
FIELDS=base.old.FIELDS
FORMS=[['locate the position of {n}','give the address for {n}','where is {n} based'],['tell me the condition of {n}','report the status for {n}','what stage is {n} in'],['give the number of units for {n}','what quantity belongs to {n}','how many items does {n} have']]
CAL=[['where would one locate {n}','which address is assigned to {n}'],['which condition is recorded for {n}','what state is {n} in'],['what is the count assigned to {n}','the number belonging to {n} is what']]
TEST=[['what is the whereabouts of {n}','{n} can be found at which site'],['how would you describe the current phase of {n}','{n} has what recorded standing'],['how large is the recorded inventory of {n}','what tally is associated with {n}']]
SCHEMAS=[base.SCHEMA_TRAIN,['finish','duration','thickness','width','volume','hardness'],base.SCHEMA_TEST]
KINDS=['positive','missing','conflict','ambiguous','absent']
FILES=['gate-fp32.safetensors','gate-int8.safetensors','gate-state.safetensors']
FINGER=hashlib.sha256(json.dumps([FORMS,CAL,TEST,SCHEMAS,KINDS,'gate25-v1',hashlib.sha256((ROOT/'fact23-state.safetensors').read_bytes()).hexdigest()]).encode()).hexdigest()
def make(seed,split,count):
 rng=random.Random(seed);rows=[]
 for i in range(count):
  kind=KINDS[i%5];generic=(i//5)%2==1;fields=SCHEMAS[split] if generic else FIELDS;field=rng.choice(fields);label=3 if generic else FIELDS.index(field)
  names=[f'n{split}_{i}_{j}' for j in range(rng.randint(3,8))];target=rng.choice(names);records={}
  for n in names:
   keys=rng.sample(fields,rng.randint(1,min(4,len(fields))))
   if n==target and field not in keys:keys.append(field)
   records[n]=[(k,f'v{rng.randrange(10**9)}') for k in keys]
  value=dict(records[target])[field]
  question=([ 'what is the {f} of {n}','report the {f} for {n}'] if split==0 else ['which {f} is listed for {n}','{n} has what {f}'])[i%2].format(f=field,n=target) if generic else rng.choice([FORMS,CAL,TEST][split][label]).format(n=target)
  if kind=='missing':records[target]=[(k,v) for k,v in records[target] if k!=field] or [(next(k for k in fields if k!=field),'other')]
  if kind=='ambiguous':question+=' and '+rng.choice([n for n in names if n!=target])
  if kind=='absent':question=question.replace(target,'unknown_entity')
  items=[]
  for n,pairs in records.items():rng.shuffle(pairs);items.append(' '.join([n]+[w for p in pairs for w in p]))
  if kind=='conflict':items.append(target+' '+field+' conflict'+str(i))
  rng.shuffle(items);p='<bos> records : '+' ; '.join(items)+' ; question : '+question+' ? answer :'
  answer=('the record lists '+value+' . <eos>' if generic else base.old.ANSWERS[label].format(name=target,value=value)+' <eos>') if kind=='positive' else '<eos>'
  rows.append((p,answer,label,kind))
 return rows
def feature(p):
 facts,q=base.parse(p);mentioned={n for n,k,v in facts}.intersection(q);allfields={k for n,k,v in facts};tokens=['ENTITY' if w in mentioned else 'FIELD' if w in allfields and w not in FIELDS else w for w in q];v=np.zeros(512,np.float32)
 for token in tokens:
  for gram in [token]+[token[j:j+3] for j in range(max(0,len(token)-2))]:v[int.from_bytes(hashlib.blake2s(gram.encode(),digest_size=4).digest(),'little')%512]+=1
 v/=max(np.linalg.norm(v),1);e=[]
 for group in [*[[k] for k in FIELDS],sorted(allfields.intersection(q)-set(FIELDS))]:
  matches={k:{val for n,key,val in facts if n in mentioned and key==k} for k in group};e.extend([float(any(matches.values())),float(any(len(x)>1 for x in matches.values()))])
 e.extend([min(len(mentioned),3)/3,float(len(mentioned)==1),float(bool(allfields.intersection(q)-set(FIELDS)))])
 return v,np.array(e,np.float32)
def data(rows):
 z=[feature(p) for p,*_ in rows];return np.stack([x for x,e in z]),np.stack([e for x,e in z])
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def softmax(x):
 z=np.exp(x-x.max(1,keepdims=True));return z/z.sum(1,keepdims=True)
def gate_features(x,e,w,b):
 pr=softmax(x@w+b);return np.concatenate([pr,e,(pr[:,:,None]*e[:,:8].reshape(-1,4,2)).reshape(-1,8)],1)
def train(out=ROOT,steps=400,resume=False):
 rows=make(2502,0,3000);x,e=data(rows);y=np.eye(4,dtype=np.float32)[[k for p,a,k,t in rows]];z=np.array([a=='<eos>' for p,a,k,t in rows],np.float32);sw=np.where(z>0,.625,2.5).astype(np.float32)
 # Fit auxiliary field interpreter exclusively on training labels.
 w=np.zeros((512,4),np.float32);b=np.zeros(4,np.float32)
 for _ in range(400):
  err=(softmax(x@w+b)-y)/len(y);w-=.8*(x.T@err+.001*w);b-=.8*err.sum(0)
 xx=gate_features(x,e,w,b);g=np.zeros(23,np.float32);c=np.zeros(1,np.float32);start=0
 if resume:
  d=load_file(str(out/FILES[2]));assert bytes(d['fingerprint']).decode()==FINGER;assert np.array_equal(w,d['field_weight']);g,c,start=d['gate_weight'],d['gate_bias'],int(d['step'][0])
 for _ in range(start,steps):
  err=(sigmoid(xx@g+c)-z)*sw/len(z);g-=.7*(xx.T@err+.001*g);c-=.7*err.sum()
 d={'field_weight':w,'field_bias':b,'gate_weight':g,'gate_bias':c};save_file(d,str(out/FILES[0]));save_file({**d,'step':np.array([steps],np.int64),'fingerprint':np.frombuffer(FINGER.encode(),np.uint8).copy()},str(out/FILES[2]));q={}
 for k,v in d.items():
  if k.endswith('weight'):
   scale=max(float(abs(v).max())/127,1e-8);q[k]=np.clip(np.rint(v/scale),-127,127).astype(np.int8);q[k+'.scale']=np.array([scale],np.float32)
  else:q[k]=v
 save_file(q,str(out/FILES[1]))
def probs(fmt,rows):
 d=load_file(str(ROOT/f'gate-{fmt}.safetensors'));d={k:v.astype(np.float32)*d.get(k+'.scale',1) for k,v in d.items() if not k.endswith('.scale')};x,e=data(rows);return sigmoid(gate_features(x,e,d['field_weight'],d['field_bias'])@d['gate_weight']+d['gate_bias'])
def benchmark():
 report={};cal=make(2504,1,600);fresh=make(2505,2,600);sets={'heldout60':base.old.TEST,'shifted120':base.prior.challenge(),'unseen120':base.novel(),'prior_paraphrase120':base.prior_paraphrases(),'prior_fresh180':base.v21.fresh(),'independent22':base.independent(),'independent23':base.new_families(),'schema120':base.novel_schema(),'missing120':base.missing(),'fresh600':fresh}
 for k in ('ambiguous','missing_known'):sets['prior_'+k]=[(r['prompt'],'<eos>',0,k) for r in json.loads((ROOT/'prior-ambiguity.json').read_text())['fp32']['results'] if r['kind']==k]
 for fmt in ('fp32','int8'):
  g=base.load(ROOT/f'fact23-{fmt}.safetensors');p=probs(fmt,cal);threshold=float(np.nextafter(np.max(p[[a!='<eos>' for _,a,_,_ in cal]]),np.float32(np.inf)));out={'threshold':threshold,'calibration_negatives_rejected':sum(int(v>=threshold and a=='<eos>') for v,(_,a,_,_) in zip(p,cal)),'suites':{}}
  for name,rows in sets.items():
   pp=probs(fmt,rows);rr=[]
   for i,(q,a,*_) in enumerate(rows):
    raw=base.generate(g,q);pred='<eos>' if pp[i]>=threshold else raw;rr.append(dict(prompt=q,expected=a,raw=raw,answer=pred,p_abstain=float(pp[i]),kind=rows[i][-1] if name=='fresh600' else ''))
   out['suites'][name]=dict(total=len(rr),raw_correct=sum(r['raw']==r['expected'] for r in rr),correct=sum(r['answer']==r['expected'] for r in rr),false_abstain=sum(r['expected']!='<eos>' and r['answer']=='<eos>' for r in rr),results=rr)
  report[fmt]=out
 (ROOT/'gate-benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
 print({f:{k:(v['raw_correct'],v['correct'],v['total'],v['false_abstain']) for k,v in a['suites'].items()} for f,a in report.items()},flush=True)
if __name__=='__main__':
 train();benchmark()
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);train(d,137);train(d,400,True)
  for f in FILES:assert (d/f).read_bytes()==(ROOT/f).read_bytes(),f
 print('Recovery exact',flush=True)
