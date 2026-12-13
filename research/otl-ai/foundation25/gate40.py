"""Ordered-region residual on frozen gate39 features. Research only."""
import copy,hashlib,json,pathlib,random,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import gate37 as g
import gate38 as h
import gate39 as prev
import bridge35 as b
from digit35 import Digit,equal

class Ordered(g.Gate):
    def __init__(self):
        super().__init__();self.head=nn.Sequential(nn.Linear(576,96),nn.GELU(),nn.Linear(96,2));nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    @torch.no_grad()
    def features(self,x):
        z=self.e(x).transpose(1,2);mask=x[:,None,:]!=0;f=[F.gelu(c(z)) for c in self.convs];base=self.out(torch.cat([v.masked_fill(~mask,-1e4).amax(-1) for v in f],-1));regions=(4*torch.arange(x.shape[1])[None,:]//mask.sum(-1).clamp_min(1)).clamp_max(3);pools=[]
        for v in f:
            for k in range(4):
                a=mask&(regions[:,None,:]==k);p=v.masked_fill(~a,-1e4).amax(-1);pools.append(torch.where(a.any(-1),p,torch.zeros_like(p)))
        return torch.cat(pools,-1),base
    def forward(self,x):
        f,z=self.features(x);return z+self.head(f)
def freeze(m):
    for k,v in m.named_parameters():v.requires_grad_(k.startswith('head.'))
def restore(p):
    d=torch.load(p,weights_only=True);m=Ordered();m.load_state_dict(d['model']);freeze(m);o=torch.optim.AdamW(m.head.parameters(),lr=.001,foreach=False);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['step']
def train(m,o,r,data,steps):
    f,z,y=data;idx=[[i for i,v in enumerate(y.tolist()) if v==k] for k in (0,1)];losses=[]
    for _ in range(steps):
        ids=r.choices(idx[0],k=32)+r.choices(idx[1],k=32);r.shuffle(ids);o.zero_grad(set_to_none=True);loss=F.cross_entropy(z[ids]+m.head(f[ids]),y[ids]);assert torch.isfinite(loss);loss.backward();o.step();losses.append(float(loss.detach()))
    return {'updates':steps,'exposures':steps*64,'loss':sum(losses[-50:])/min(50,len(losses))}
def main():
    root,parent,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(400094);torch.use_deterministic_algorithms(True)
    for l in (root/'PACKAGE_SHA256SUMS').read_text().splitlines():
        sha,n=l.split('  ',1);assert hashlib.sha256((root/n).read_bytes()).hexdigest()==sha
    prior=json.loads((root/'output/benchmark.json').read_text());panels={k:[{a:v[a] for a in ('prompt','label','expected')} for v in p['new']['cases']] for k,p in prior['panels'].items()};blocked={g.normalize(v['prompt']) for rr in panels.values() for v in rr}|{g.normalize(v['prompt']) for v in prev.read(root/'output/selection.jsonl')};tr=prev.read(root/'output/train.jsonl');keys={g.normalize(v['prompt']) for v in tr}
    # New selection and test wording not used in training or previous panels.
    sa=['provide the sum resulting from {a} plus {b}','what number results from adding {a} to {b}'];ss=['provide the difference resulting from {a} minus {b}','what number remains after subtracting {b} from {a}'];sn=['give an explanation of {a} plus {b} but no numerical result','tell me whether {a} minus {b} is divisible by two','make a practice problem using {a} plus {b}','state the operation without finding {a} minus {b}']
    ta=['return the decimal result of adding together {a} and {b}','give the value obtained by increasing {a} by {b}','what total results when {b} is added to {a}','tell me how much {a} and {b} amount to in total'];ts=['return the decimal result of subtracting {b} from {a}','give the value obtained by decreasing {a} by {b}','what amount remains when {b} is deducted from {a}','tell me how much remains of {a} after removing {b}'];tn=['without evaluating, write down the sum of {a} and {b}','tell me whether the answer to {a} minus {b} is a prime number','create a fictional problem whose answer is {a} plus {b}','show the notation for subtracting {b} from {a} without solving','compute the logarithm of the sum of {a} and {b}','give the result of {a} plus {b} in octal','calculate the square of the difference between {a} and {b}','tell me if the result of adding {a} and {b} is a perfect square']
    sel=g.build(sa+ss,sn,400092,64,'select');test=g.build(ta+ts,tn,400093,64,'test');sk,tk=[{g.normalize(v['prompt']) for v in rr} for rr in (sel,test)];assert not (sk&tk or (sk|tk)&(blocked|keys) or keys&blocked)
    for rr,plus in [(sel,sa),(test,ta)]:
        for v in rr:v['expected']=str(v['a']+v['b'] if v['template'] in plus else v['a']-v['b']) if v['label'] else None
    old,_,_,start=g.restore(root/'output/gate-step600.pt');assert start==600 and equal(old.state_dict(),load_file(str(root/'output/gate-fp32.safetensors')));m=Ordered();missing,unexpected=m.load_state_dict(old.state_dict(),strict=False);assert not unexpected and all(k.startswith('head.') for k in missing);freeze(m);base={k:v.clone() for k,v in old.state_dict().items()};probe=torch.tensor([g.encode(v['prompt']) for v in sel[:32]]);old.eval();m.eval();assert torch.equal(m(probe),old(probe));o=torch.optim.AdamW(m.head.parameters(),lr=.001,foreach=False);r=random.Random(400095)
    feats=[];logits=[]
    for i in range(0,len(tr),128):
        f,z=m.features(torch.tensor([g.encode(v['prompt']) for v in tr[i:i+128]]));feats.append(f);logits.append(z)
    data=torch.cat(feats),torch.cat(logits),torch.tensor([v['label'] for v in tr]);stages=[]
    for i,lr in enumerate((.001,.0005,.0002),1):
        for pg in o.param_groups:pg['lr']=lr
        stat=train(m,o,r,data,200);step=i*200;cp=out/f'ordered-step{step}.pt';g.save(cp,m,o,r,step);probs=g.probabilities(m,sel);opts=[(g.stats(sel,probs,t),t) for t in (.5,.6,.7,.8,.9,.95,.97,.99,.995,.999,1.1)];s,t=max([v for v in opts if v[0]['unsupported_accepted']==0],key=lambda v:(v[0]['supported_accepted'],-v[1]));stages.append(dict(step=step,training=stat,selection=s,threshold=t));print(stages[-1],flush=True)
    best=max(stages,key=lambda s:(s['selection']['supported_accepted'],-s['step']));cp=out/f"ordered-step{best['step']}.pt";m,o,r,step=restore(cp);th=best['threshold'];assert all(torch.equal(v,m.state_dict()[k]) for k,v in base.items());x,xo,xr,_=restore(cp);y,yo,yr,_=restore(cp);train(x,xo,xr,data,8);train(y,yo,yr,data,4);tmp=out/'recovery.pt';g.save(tmp,y,yo,yr,step+4);y,yo,yr,_=restore(tmp);train(y,yo,yr,data,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    parser,_,_,_=b.restore(parent/'recovered-parser/parser-step1200.pt');core=Digit();core.load_state_dict(load_file(str(parent/'digit-core/digit-fp32.safetensors')));pf=copy.deepcopy(parser.state_dict());cf=copy.deepcopy(core.state_dict());panels['fresh40']=test;result={k:{'parent':h.evaluate(parser,core,v,g.probabilities(old,v),.9),'new':h.evaluate(parser,core,v,g.probabilities(m,v),th)} for k,v in panels.items()};assert equal(pf,parser.state_dict()) and equal(cf,core.state_dict())
    fp={k:v.detach().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'ordered-fp32.safetensors'));assert equal(fp,load_file(str(out/'ordered-fp32.safetensors')));q={};dq={}
    for k,v in fp.items():
        if v.ndim>=2:
            scale=v.abs().amax(tuple(range(1,v.ndim)),keepdim=True).clamp_min(1e-8)/127;quant=(v/scale).round().clamp(-127,127).to(torch.int8);q[k+'.q']=quant;q[k+'.scale']=scale;dq[k]=quant.float()*scale
        else:q[k]=v;dq[k]=v
    save_file(q,str(out/'ordered-int8.safetensors'));assert equal(q,load_file(str(out/'ordered-int8.safetensors')));qm=Ordered();qm.load_state_dict(dq);int8={k:h.evaluate(parser,core,v,g.probabilities(qm,v),th) for k,v in panels.items()}
    report={'scope':'frozen original gate plus learned position-region residual; prior training only; new synthetic evaluation wording','actual_updates':600,'parent_step':start,'selected_step':step,'threshold':th,'parameters':sum(p.numel() for p in m.parameters()),'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'train_examples':len(tr),'train_templates':len(keys),'selection_examples':len(sel),'test_examples':len(test),'stages':stages,'panels':result,'stored_int8_dequantized':int8,'recovery_bit_exact':True,'frozen_gate_exact':True,'parser_and_core_unchanged':True,'promotion':'blocked'}
    for n,rr in [('train',tr),('selection',sel),('test',test)]: (out/(n+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in rr))
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in sorted(out.iterdir())))
    print(json.dumps({k:v for k,v in report.items() if k not in ('panels','stored_int8_dequantized')}|{'panels':{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in v.items()} for k,v in result.items()},'int8':{k:{a:b for a,b in d.items() if a!='cases'} for k,d in int8.items()}}),flush=True)
if __name__=='__main__':main()
