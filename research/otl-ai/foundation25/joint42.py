"""Research-only joint intent/order classifier. Explicit unsigned syntax constraint;
learned digit executor is unchanged. Synthetic templates are not open-domain evidence."""
import hashlib,json,pathlib,random,re,sys,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'parent41'))
from digit35 import Digit,predict,equal
import gate37 as g
D=2048
TRAIN={1:['sum {a} and {b}','combine {a} with {b} numerically','add {a} to {b}','compute {a} + {b}','{a} plus {b} equals what','total the values {a} and {b}','increase {a} by {b}'],2:['{a} minus {b} equals what','compute {a} - {b}','decrease {a} by {b}','deduct from {a} the amount {b}','start with {a} and remove {b}','reduce the value {a} by {b}'],3:['subtract {b} from {a}','deduct {b} from {a}','remove {b} from the quantity {a}','take {b} off {a}'],0:['multiply {a} by {b}','divide {a} by {b}','compare {a} against {b}','find the average of {a} and {b}','raise {a} to exponent {b}','find the remainder dividing {a} by {b}']}
SELECT={1:['give the total obtained by adding {a} and {b}','determine the sum of the quantities {a} and {b}'],2:['determine the value after decreasing {a} by {b}','give the numerical answer to {a} minus {b}'],3:['compute what is left after removing {b} from the amount {a}','what remains after deducting {b} from {a}'],0:['describe without solving the sum of {a} and {b}','is the difference between {a} and {b} even','write a sentence containing {a} minus {b}','compute the quotient of {a} and {b}','add {a} and {b} then double that result','do not evaluate {a} minus {b}']}
TEST={1:['what is the combined numerical amount of {a} and {b}','give the answer obtained when adding {b} onto {a}','evaluate the sum made from {a} and {b}','how many units altogether after joining {a} with {b}'],2:['give what remains if the quantity {a} loses {b}','calculate the remainder after {a} is reduced by {b}','take the amount {a} and diminish it by {b}','find the numerical answer when {a} has {b} taken away'],3:['what number remains when you deduct {b} from the value {a}','give the result of taking {b} out of the amount {a}','how much remains after removing {b} from the value {a}','calculate what is left when {b} is taken off {a}'],0:['explain the meaning of adding {a} to {b} without an answer','repeat the question about {a} plus {b} in french','does adding {a} and {b} make an even number','subtract {b} from {a} and then divide the answer by two','find the geometric mean of {a} and {b}','which is the smaller value {a} or {b}','do not actually calculate {a} minus {b}','describe a method for removing {b} from {a} rather than solve it','write a word problem involving {a} plus {b}','express the sum of {a} and {b} in binary','is {a} greater than twice {b}','what is the product formed by {a} and {b}']}
def shape(t):return g.normalize(t.format(a=73,b=19))
def data(parent):
 prior=json.loads((parent/'output/benchmark.json').read_text());panels={k:[{a:v[a] for a in ('prompt','label','expected')} for v in p['new']['cases']] for k,p in prior['panels'].items()}
 blocked={g.normalize(v['prompt']) for rows in panels.values() for v in rows}|{g.normalize(json.loads(l)['prompt']) for l in (parent/'output/selection.jsonl').open()}
 train={k:list(v) for k,v in TRAIN.items()}
 for k in (1,2,3):
  base=TRAIN[k];train[k]+=[p+t+s for t in base for p in ('please ','kindly ','for practice, ','') for s in (' now',' as a number',' for me','')];train[0]+=[p+t for t in base for p in ('explain the instruction: ','quote: ','do not solve: ','translate: ','is it correct to ','write an example of ')]+[t+s for t in base for s in (' without evaluating',' and then square it',' but only give a hint',' and report whether it is odd')]
 def uniq(groups,exclude):
  out={};seen=set()
  for k,ts in groups.items():
   out[k]=[]
   for t in ts:
    key=shape(t)
    if key in exclude or key in seen:continue
    seen.add(key);out[k].append(t)
  assert all(out.values());return out,seen
 train,tr=uniq(train,blocked);select,sel=uniq(SELECT,blocked|tr);test,te=uniq(TEST,blocked|tr|sel);assert not(tr&sel or tr&te or sel&te or (tr|sel|te)&blocked)
 def rows(groups,seed,n,split):
  r=random.Random(seed);out=[]
  for k,ts in groups.items():
   for t in ts:
    for _ in range(n):
     while True:
      a=r.randrange(10,100) if split!=2 else r.randrange(100,10**9);b=r.randrange(1,a);bucket=int(hashlib.sha256(f'{a}:{b}'.encode()).hexdigest()[:8],16)%10
      if (split==0 and bucket>=3) or (split==1 and bucket==2) or (split==2 and bucket<2):break
     out.append({'prompt':t.format(a=a,b=b),'class':k,'label':int(k>0),'expected':None if k==0 else str(a+b if k==1 else a-b),'template':t,'a':a,'b':b})
  return out
 return rows(train,420271,16,0),rows(select,420272,64,1),rows(test,420273,64,2),panels

def feature(s):
 s=g.normalize(s);w=['^']+re.findall(r'[a-z]+|#|[^\w\s]',s)+['$'];x=torch.zeros(D)
 def add(f):x[int.from_bytes(hashlib.sha256(f.encode()).digest()[:4],'little')%D]+=1
 for i in range(len(w)):
  for n in (1,2,3):
   if i+n<=len(w):add('w:'+ ' '.join(w[i:i+n]));add(f'p{min(3,i*4//len(w))}:'+ ' '.join(w[i:i+n]))
 for n in (3,4,5):
  for i in range(len(s)-n+1):add('c:'+s[i:i+n])
 return x.clamp(max=3)/3
class Joint(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(D,96),nn.GELU(),nn.Linear(96,4))
 def forward(self,x):return self.net(x)
def encode(rows):
 keys=list(dict.fromkeys(g.normalize(v['prompt']) for v in rows));lookup={k:i for i,k in enumerate(keys)};return torch.stack([feature(k) for k in keys]),torch.tensor([lookup[g.normalize(v['prompt'])] for v in rows])
@torch.no_grad()
def probs(m,rows):
 x,ix=encode(rows);return m(x).softmax(-1)[ix]
def training(m,o,r,x,y,n):
 groups=[(y==k).nonzero().flatten().tolist() for k in range(4)];losses=[]
 for _ in range(n):
  ids=[i for q in groups for i in r.choices(q,k=16)];r.shuffle(ids);o.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x[ids]),y[ids]);assert torch.isfinite(loss);loss.backward();o.step();losses.append(float(loss.detach()))
 return {'updates':n,'example_exposures':64*n,'loss_last50':sum(losses[-50:])/min(50,len(losses))}
def save(p,m,o,r,step):torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'sampler':r.getstate(),'step':step},p)
def restore(p):
 d=torch.load(p,weights_only=True);m=Joint();m.load_state_dict(d['model']);o=torch.optim.AdamW(m.parameters(),lr=.002,foreach=False);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['step']
@torch.no_grad()
def evaluate(core,rows,p,threshold):
 confidence,cls=p.max(1);ids=[];args=[]
 for i,(row,k,c) in enumerate(zip(rows,cls.tolist(),confidence.tolist())):
  if k==0 or c<threshold or not g.structural(row['prompt']):continue
  a,b=map(int,re.findall(r'[0-9]+',row['prompt']));a,b=(b,a) if k==3 else (a,b)
  if k!=1 and a<b:continue
  if k==1:a,b=max(a,b),min(a,b)
  ids.append(i);args.append((0 if k==1 else 1,a,b))
 ans=dict(zip(ids,predict(core,args)));cases=[dict(v,prediction=ans.get(i),predicted_class=int(cls[i]),confidence=float(confidence[i])) for i,v in enumerate(rows)]
 return {'supported':sum(v['label'] for v in cases),'unsupported':sum(not v['label'] for v in cases),'supported_exact':sum(v['label'] and v['prediction']==v['expected'] for v in cases),'unsupported_rejected':sum(not v['label'] and v['prediction'] is None for v in cases),'wrong_supported':sum(v['label'] and v['prediction'] is not None and v['prediction']!=v['expected'] for v in cases),'cases':cases}
def slim(d):return {k:v for k,v in d.items() if k!='cases'}
def main():
 parent,corepath,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=False);torch.set_num_threads(2);torch.manual_seed(420274);torch.use_deterministic_algorithms(True)
 tr,sel,test,panels=data(parent);m=Joint();o=torch.optim.AdamW(m.parameters(),lr=.002,foreach=False);r=random.Random(420275);core=Digit();core.load_state_dict(load_file(str(corepath)));core.eval();frozen={k:v.clone() for k,v in core.state_dict().items()};x,ix=encode(tr);x=x[ix];y=torch.tensor([v['class'] for v in tr]);stages=[]
 for i,lr in enumerate((.002,.001,.0005),1):
  for pg in o.param_groups:pg['lr']=lr
  stat=training(m,o,r,x,y,200);step=i*200;save(out/f'joint-step{step}.pt',m,o,r,step);p=probs(m,sel);opts=[(slim(evaluate(core,sel,p,th)),th) for th in (.5,.6,.7,.8,.9,.95,.99,.999,1.1)];d,th=max((v for v in opts if v[0]['unsupported_rejected']==v[0]['unsupported'] and v[0]['wrong_supported']==0),key=lambda v:(v[0]['supported_exact'],-v[1]));stages.append({'step':step,'training':stat,'selection':d,'threshold':th});print(stages[-1],flush=True)
 best=max(stages,key=lambda v:(v['selection']['supported_exact'],-v['step']));step=best['step'];th=best['threshold'];cp=out/f'joint-step{step}.pt';m,o,r,_=restore(cp);a,ao,ar,_=restore(cp);b,bo,br,_=restore(cp);training(a,ao,ar,x,y,8);training(b,bo,br,x,y,4);tmp=out/'recovery.pt';save(tmp,b,bo,br,step+4);b,bo,br,_=restore(tmp);training(b,bo,br,x,y,4);tmp.unlink();assert equal(a.state_dict(),b.state_dict()) and equal(ao.state_dict(),bo.state_dict()) and ar.getstate()==br.getstate()
 fp={k:v.detach().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'joint-fp32.safetensors'));assert equal(fp,load_file(str(out/'joint-fp32.safetensors')));q={};dq={}
 for k,v in fp.items():
  if v.ndim==2:
   s=v.abs().amax(1,keepdim=True).clamp_min(1e-8)/127;z=(v/s).round().clamp(-127,127).to(torch.int8);q[k+'.q']=z;q[k+'.scale']=s;dq[k]=z.float()*s
  else:q[k]=v;dq[k]=v
 save_file(q,str(out/'joint-int8.safetensors'));assert equal(q,load_file(str(out/'joint-int8.safetensors')));qm=Joint();qm.load_state_dict(dq);panels['fresh_joint42']=test;result={k:evaluate(core,v,probs(m,v),th) for k,v in panels.items()};quant={k:evaluate(core,v,probs(qm,v),th) for k,v in panels.items()};assert equal(frozen,core.state_dict());report={'scope':'independent learned joint intent and operand-order classification; unsigned two-operand structural gate; frozen learned digit executor; synthetic templates only','actual_updates':600,'train_examples':len(tr),'train_templates':len({g.normalize(v['prompt']) for v in tr}),'selection_examples':len(sel),'test_examples':len(test),'parameters':sum(p.numel() for p in m.parameters()),'selected_step':step,'threshold':th,'stages':stages,'recovery_bit_exact':True,'digit_core_unchanged':True,'panels':result,'int8':quant,'promotion':'blocked'}
 for n,rr in [('train',tr),('selection',sel),('test',test)]: (out/f'{n}.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rr))
 (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())));print(json.dumps({k:v for k,v in report.items() if k not in ('panels','int8')}|{'panels':{k:slim(v) for k,v in result.items()},'int8':{k:slim(v) for k,v in quant.items()}}),flush=True)
if __name__=='__main__':main()
