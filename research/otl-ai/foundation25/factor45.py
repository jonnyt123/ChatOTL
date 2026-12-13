"""Factorized intent and operand-order experiment. Frozen digit core; synthetic only."""
import hashlib,json,pathlib,random,re,sys,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import joint42 as j
from digit35 import Digit,predict,equal
TRAIN={1:['calculate the addition of {a} and {b}','add together {a} and {b}','combine the amounts {a} and {b}','compute the total for {a} plus {b}','give {a} increased by {b}'],2:['calculate {a} less {b}','lower {a} by {b}','compute the amount left from {a} after losing {b}','give {a} decreased by {b}','deduct an amount of {b} from {a}'],3:['take away {b} from {a}','remove an amount of {b} from {a}','subtract a quantity of {b} from {a}','deduct {b} out of {a}','take {b} away from a starting amount of {a}']}
# Class 2 lists a before b; class 3 lists b before a. Correct all template labels explicitly.
TRAIN[3].append(TRAIN[2].pop())
POS=['{}','please {}','for this calculation, {}','can you {}','numerically, {}','for the exercise, {}','{} and give the answer','{} as an integer']
NEG=['explain how to {} without solving','quote the instruction to {}','do not {}','translate the request to {}','{} then multiply the result','{} and tell me if it is even','write a story about how to {}','{} but provide no numerical result']
SELECT={1:['work out the total of {a} plus {b}','determine {a} increased by {b}'],2:['compute {a} diminished by {b}','find {a} decreased by the amount {b}'],3:['find the result of deducting {b} from a starting value of {a}','remove {b} from a starting amount of {a}']}
TEST={1:['work out how much {a} and {b} make when added','give the numerical total of the quantities {a} and {b}','calculate the combined value of {a} with {b}'],2:['work out the value of {a} after a decrease of {b}','find the amount left when {a} loses a quantity of {b}','evaluate {a} less the quantity {b}'],3:['give the amount remaining after taking {b} away from {a}','work out the result of removing {b} from the starting value {a}','find the answer to subtracting {b} from an initial value of {a}']}
# Distinct wrapper families per partition; no previous evaluation wording used for training.
WRAPS=[(POS,NEG),(['would you {}','{} for this numerical exercise'],['give instructions to {} but no answer','{} and then find its square root']),(['solve this request: {}','{} and state the resulting number'],['summarize the command to {} without carrying it out','{} and report whether the result is prime'])]
class Factor(nn.Module):
 def __init__(self):
  super().__init__();self.shared=nn.Sequential(nn.Linear(j.D,128),nn.GELU());self.intent=nn.Linear(128,2);self.op=nn.Linear(128,3)
 def forward(self,x):
  h=self.shared(x);return self.intent(h),self.op(h)
def shape(t):return j.g.normalize(t.format(a=73,b=19))
def build(parent):
 old=json.loads((parent/'joint-output/benchmark.json').read_text());blocked={j.g.normalize(v['prompt']) for p in old['panels'].values() for v in p['cases']}
 for name in ('train','selection','test'):
  blocked|={j.g.normalize(json.loads(l)['prompt']) for l in (parent/'joint-output'/f'{name}.jsonl').open()}
 used=set(blocked);sets=[]
 for split,base in enumerate((TRAIN,SELECT,TEST)):
  rng=random.Random(4501+split);rows=[]
  for k,ts in base.items():
   for t in ts:
    for label,wraps in ((1,WRAPS[split][0]),(0,WRAPS[split][1])):
     for wrap in wraps:
      template=wrap.format(t);key=shape(template)
      if key in used:continue
      used.add(key)
      for i in range(24 if split==0 else 64):
       while True:
        a=rng.randrange(10,100) if split!=2 else rng.randrange(100,10**8);b=rng.randrange(1,a);bucket=int(hashlib.sha256(f'{a}:{b}'.encode()).hexdigest()[:8],16)%10
        if (split==0 and bucket>=3) or (split==1 and bucket==2) or (split==2 and bucket<2):break
       rows.append(dict(prompt=template.format(a=a,b=b),label=label,operation=k-1,expected=str(a+b if k==1 else a-b) if label else None,a=a,b=b,template=template))
  assert rows;sets.append(rows)
 return sets, {k:[{a:v[a] for a in ('prompt','label','expected')} for v in p['cases']] for k,p in old['panels'].items()}
def train(m,o,r,data,steps):
 x,y,z=data;groups=[(y==k).nonzero().flatten().tolist() for k in (0,1)];losses=[]
 for _ in range(steps):
  ids=r.choices(groups[0],k=32)+r.choices(groups[1],k=32);o.zero_grad(set_to_none=True);a,b=m(x[ids]);loss=F.cross_entropy(a,y[ids])+F.cross_entropy(b,z[ids]);assert torch.isfinite(loss);loss.backward();o.step();losses.append(float(loss.detach()))
 return {'updates':steps,'exposures':64*steps,'last_loss':sum(losses[-50:])/min(50,len(losses))}
@torch.no_grad()
def probs(m,rows):
 x,ix=j.encode(rows);a,b=m(x);p=a.softmax(-1);q=b.softmax(-1);return torch.cat((p[:,0:1],p[:,1:2]*q),1)[ix]
def save(p,m,o,r,step):torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),sampler=r.getstate(),step=step),p)
def restore(p):
 d=torch.load(p,weights_only=True);m=Factor();m.load_state_dict(d['model']);o=torch.optim.AdamW(m.parameters(),lr=.002,foreach=False);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['step']
def main():
 parent,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=False);torch.manual_seed(4504);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 (tr,sel,test),panels=build(parent);core=Digit();core.load_state_dict(load_file(str(parent/'digit-core/digit-fp32.safetensors')));frozen={k:v.clone() for k,v in core.state_dict().items()};core.eval();m=Factor();o=torch.optim.AdamW(m.parameters(),lr=.002,foreach=False);r=random.Random(4505);x,ix=j.encode(tr);data=x[ix],torch.tensor([v['label'] for v in tr]),torch.tensor([v['operation'] for v in tr]);stages=[]
 for i,lr in enumerate((.002,.001,.0005),1):
  for g in o.param_groups:g['lr']=lr
  stat=train(m,o,r,data,200);step=i*200;save(out/f'factor-step{step}.pt',m,o,r,step);p=probs(m,sel);opts=[(j.slim(j.evaluate(core,sel,p,t)),t) for t in (.4,.5,.6,.7,.8,.9,.95,.99,1.1)];eligible=[v for v in opts if v[0]['unsupported_rejected']==v[0]['unsupported'] and v[0]['wrong_supported']==0];d,th=max(eligible,key=lambda v:(v[0]['supported_exact'],-v[1]));stages.append(dict(step=step,training=stat,selection=d,threshold=th));print(stages[-1],flush=True)
 best=max(stages,key=lambda v:(v['selection']['supported_exact'],-v['step']));step=best['step'];th=best['threshold'];cp=out/f'factor-step{step}.pt';m,o,r,_=restore(cp);a,ao,ar,_=restore(cp);b,bo,br,_=restore(cp);train(a,ao,ar,data,8);train(b,bo,br,data,4);tmp=out/'resume.pt';save(tmp,b,bo,br,step+4);b,bo,br,_=restore(tmp);train(b,bo,br,data,4);tmp.unlink();assert equal(a.state_dict(),b.state_dict()) and equal(ao.state_dict(),bo.state_dict()) and ar.getstate()==br.getstate()
 fp={k:v.detach().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'factor-fp32.safetensors'));assert equal(fp,load_file(str(out/'factor-fp32.safetensors')));q={};dq={}
 for k,v in fp.items():
  if v.ndim==2:
   s=v.abs().amax(1,keepdim=True).clamp_min(1e-8)/127;z=(v/s).round().clamp(-127,127).to(torch.int8);q[k+'.q']=z;q[k+'.scale']=s;dq[k]=z.float()*s
  else:q[k]=v;dq[k]=v
 save_file(q,str(out/'factor-int8.safetensors'));qm=Factor();qm.load_state_dict(dq);panels['fresh45']=test;results={k:j.evaluate(core,v,probs(m,v),th) for k,v in panels.items()};quant={k:j.evaluate(core,v,probs(qm,v),th) for k,v in panels.items()};assert equal(frozen,core.state_dict());report=dict(scope='factorized intent and operation heads, paired wrapper curriculum, synthetic only',actual_updates=600,train_examples=len(tr),selection_examples=len(sel),test_examples=len(test),train_templates=len({j.g.normalize(v['prompt']) for v in tr}),selected_step=step,threshold=th,stages=stages,recovery_bit_exact=True,digit_core_unchanged=True,panels=results,int8=quant,promotion='blocked')
 for n,rr in [('train',tr),('selection',sel),('test',test)]: (out/f'{n}.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rr))
 (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())));print(json.dumps({k:v for k,v in report.items() if k not in ('panels','int8')}|{'panels':{k:j.slim(v) for k,v in results.items()},'int8':{k:j.slim(v) for k,v in quant.items()}}),flush=True)
if __name__=='__main__':main()
