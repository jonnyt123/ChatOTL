"""Continued evidence classifier with broad matched training and fixed calibration.
Original Batch26 parameters are restored, decoder is never updated here.
"""
import hashlib,json,random,tempfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
import gate26 as prior
import factcopy27 as gen
ROOT=Path(__file__).resolve().parent
FILES=['evidence27-fp32.safetensors','evidence27-int8.safetensors','evidence27-state.safetensors']
FINGER=hashlib.sha256((hashlib.sha256((ROOT/'evidence26-state.safetensors').read_bytes()).hexdigest()+'gate27-v1').encode()).hexdigest()
# Different entities, schemas and matched contrast groups; retain earlier training examples.
FORMS=[['where can {n} be located','which address belongs to {n}','what is the recorded position of {n}','locate the site for {n}'],['what classification is assigned to {n}','which condition is reported for {n}','what phase is {n} in','give the recorded status of {n}'],['how many units belong to {n}','what tally is listed for {n}','give the aggregate for {n}','what amount does {n} have']]
SCHEMAS=[['hardness','conductivity','thickness','finish','length','duration','brightness','voltage'],['porosity','reflectivity','diameter','mass','current','volume'],['viscosity','resilience','permeability','contrast','tension','density']]
def make(seed,split,count):
 rng=random.Random(seed);rows=[]
 for i in range(count//5):
  generic=i%2==1;fields=SCHEMAS[split] if generic else prior.FIELDS;field=rng.choice(fields);label=3 if generic else prior.FIELDS.index(field)
  names=[f'g{split}_{i}_{j}' for j in range(rng.randint(3,9))];target=rng.choice(names);records={}
  for n in names:
   keys=rng.sample(fields,rng.randint(1,min(4,len(fields))))
   if n==target and field not in keys:keys.append(field)
   records[n]=[(k,f'u{rng.randrange(10**9)}') for k in keys]
  value=dict(records[target])[field]
  if generic:
   forms=[['what is the {f} of {n}','which {f} is recorded for {n}','give the {f} for {n}'],['which {f} is assigned to {n}','report the {f} listed for {n}'],['what does the file list as {f} for {n}','the {f} assigned to {n} is what']]
   q=rng.choice(forms[split]).format(f=field,n=target)
  else:
   forms=FORMS if split==0 else prior.CAL if split==1 else [['what are the coordinates recorded as the whereabouts of {n}','which place is specified for {n}'],['what standing does the entry assign to {n}','what is the prevailing condition of {n}'],['which quantity is recorded against {n}','what number of units is assigned to {n}']]
   q=rng.choice(forms[label]).format(n=target)
  answer=('the record lists '+value+' . <eos>' if generic else gen.old.ANSWERS[label].format(name=target,value=value)+' <eos>')
  for kind in prior.KINDS:
   rr={n:list(pairs) for n,pairs in records.items()};qq=q
   if kind=='missing':rr[target]=[(k,v) for k,v in rr[target] if k!=field] or [(next(k for k in fields if k!=field),'other')]
   if kind=='ambiguous':qq+=' and '+next(n for n in names if n!=target)
   if kind=='absent':qq=qq.replace(target,'absent_entity')
   items=[]
   for n,pairs in rr.items():rng.shuffle(pairs);items.append(' '.join([n]+[w for pair in pairs for w in pair]))
   if kind=='conflict':items.append(target+' '+field+' conflicting_value')
   rng.shuffle(items);p='<bos> records : '+' ; '.join(items)+' ; question : '+qq+' ? answer :'
   rows.append((p,answer if kind=='positive' else '<eos>',label,kind))
 return rows

def train(out=ROOT,steps=1000,resume=False):
 rows=prior.make(26001,0,6000)+make(27001,0,6000);x,e=prior.data(rows);y=np.eye(4,dtype=np.float32)[[k for p,a,k,t in rows]];z=np.array([a=='<eos>' for p,a,k,t in rows],np.float32);sw=np.where(z>0,.625,2.5).astype(np.float32)
 d=load_file(str(ROOT/'evidence26-state.safetensors'));w,b=d['field_weight'].copy(),d['field_bias'].copy()
 # Fixed field-interpreter continuation; deterministic replay before every gate resume.
 for _ in range(400):
  err=(prior.softmax(x@w+b)-y)/len(y);w-=.8*(x.T@err+.0001*w);b-=.8*err.sum(0)
 xx=prior.gate_features(x,e,w,b);g,c=d['gate_weight'].copy(),d['gate_bias'].copy();start=600
 if resume:
  d=load_file(str(out/FILES[2]));assert bytes(d['fingerprint']).decode()==FINGER;assert np.array_equal(w,d['field_weight']);g,c,start=d['gate_weight'],d['gate_bias'],int(d['step'][0])
 for _ in range(start,steps):
  err=(prior.sigmoid(xx@g+c)-z)*sw/len(z);g-=.6*(xx.T@err+.0001*g);c-=.6*err.sum()
 d={'field_weight':w,'field_bias':b,'gate_weight':g,'gate_bias':c};save_file(d,str(out/FILES[0]));save_file({**d,'step':np.array([steps],np.int64),'fingerprint':np.frombuffer(FINGER.encode(),np.uint8).copy()},str(out/FILES[2]));q={}
 for k,v in d.items():
  if k.endswith('weight'):
   scale=max(float(abs(v).max())/127,1e-8);q[k]=np.clip(np.rint(v/scale),-127,127).astype(np.int8);q[k+'.scale']=np.array([scale],np.float32)
  else:q[k]=v
 save_file(q,str(out/FILES[1]))
def probs(fmt,rows):
 d=load_file(str(ROOT/f'evidence27-{fmt}.safetensors'));d={k:v.astype(np.float32)*d.get(k+'.scale',1) for k,v in d.items() if not k.endswith('.scale')};x,e=prior.data(rows);return prior.sigmoid(prior.gate_features(x,e,d['field_weight'],d['field_bias'])@d['gate_weight']+d['gate_bias'])
def benchmark():
 report={};cal=prior.make(26002,1,1200)+make(27002,1,1200);fresh=make(27003,2,1200);old=json.loads((ROOT/'evidence26-benchmark.json').read_text())
 for fmt in ('fp32','int8'):
  p=probs(fmt,cal);threshold=float(np.nextafter(np.max(p[[a!='<eos>' for _,a,_,_ in cal]]),np.float32(np.inf)));model=gen.load(ROOT/f'fact27-{fmt}.safetensors');out={'threshold':threshold,'suites':{}};sets={k:[(r['prompt'],r['expected'],0,r['kind']) for r in s['results']] for k,s in old[fmt]['suites'].items()};sets['fresh27_1200']=fresh
  for name,rows in sets.items():
   pp=probs(fmt,rows);rr=[]
   for i,(q,a,_,kind) in enumerate(rows):
    raw=gen.generate(model,q);pred='<eos>' if pp[i]>=threshold else raw;rr.append(dict(prompt=q,expected=a,raw=raw,answer=pred,p_abstain=float(pp[i]),kind=kind))
   out['suites'][name]=dict(total=len(rr),raw_correct=sum(r['raw']==r['expected'] for r in rr),correct=sum(r['answer']==r['expected'] for r in rr),false_abstain=sum(r['expected']!='<eos>' and r['answer']=='<eos>' for r in rr),results=rr)
  report[fmt]=out
 (ROOT/'evidence27-benchmark.json').write_text(json.dumps(report,indent=2)+'\n');print({f:{k:(v['correct'],v['total'],v['false_abstain']) for k,v in a['suites'].items()} for f,a in report.items()},flush=True)
if __name__=='__main__':
 train();benchmark()
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);train(d,771);train(d,1000,True)
  for f in FILES:assert (d/f).read_bytes()==(ROOT/f).read_bytes(),f
 print('Recovery exact')
