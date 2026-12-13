"""Lexical residual intent control, frozen numerical pipeline; research only."""
import copy, hashlib, json, pathlib, random, re, sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import gate37 as g
import gate38 as h
import gate40 as old40
import bridge35 as b
from digit35 import Digit,equal
D=2048

def features(s):
    w=['^']+re.findall(r'[a-z]+|#|[^\w\s]',g.normalize(s))+['$'];x=torch.zeros(D)
    for n in (1,2,3):
        for i in range(len(w)-n+1):
            k=int.from_bytes(hashlib.sha256(' '.join(w[i:i+n]).encode()).digest()[:4],'little')%D;x[k]+=1
    return x.clamp(max=2)
class Lexical(old40.Ordered):
    def __init__(self):
        super().__init__();self.lex=nn.Sequential(nn.Linear(D,64),nn.GELU(),nn.Linear(64,2));nn.init.zeros_(self.lex[-1].weight);nn.init.zeros_(self.lex[-1].bias)
    def forward(self,x,f):return super().forward(x)+self.lex(f)
def freeze(m):
    for k,v in m.named_parameters():v.requires_grad_(k.startswith('lex.'))
def restore(p):
    d=torch.load(p,weights_only=True);m=Lexical();m.load_state_dict(d['model']);freeze(m);o=torch.optim.AdamW(m.lex.parameters(),lr=.001,foreach=False);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['step']
def train(m,o,r,data,steps):
    f,z,y=data;idx=[[i for i,v in enumerate(y.tolist()) if v==k] for k in (0,1)];loss=[]
    for _ in range(steps):
        ids=r.choices(idx[0],k=32)+r.choices(idx[1],k=32);r.shuffle(ids);o.zero_grad(set_to_none=True);l=F.cross_entropy(z[ids]+m.lex(f[ids]),y[ids]);assert torch.isfinite(l);l.backward();o.step();loss.append(float(l.detach()))
    return {'updates':steps,'exposures':64*steps,'last_loss':sum(loss[-50:])/min(50,len(loss))}
@torch.no_grad()
def inputs(rr):
    keys=list(dict.fromkeys(g.normalize(v['prompt']) for v in rr));lookup={k:i for i,k in enumerate(keys)};ix=torch.tensor([lookup[g.normalize(v['prompt'])] for v in rr]);return torch.tensor([g.encode(k) for k in keys]),torch.stack([features(k) for k in keys]),ix
@torch.no_grad()
def probs(m,rr,lex=True):
    m.eval();x,f,ix=inputs(rr);p=torch.cat([(m(a,c) if lex else m(a)).softmax(-1)[:,1] for a,c in zip(x.split(128),f.split(128))]);return p[ix].tolist()
def read(p):return [json.loads(l) for l in p.open()]
def main():
    root,base,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(410094);torch.use_deterministic_algorithms(True)
    for line in (root/'PACKAGE_SHA256SUMS').read_text().splitlines():
        sha,n=line.split('  ',1);assert hashlib.sha256((root/n).read_bytes()).hexdigest()==sha
    old,_,_,_=old40.restore(root/'output/ordered-step200.pt');old.eval();m=Lexical();missing,extra=m.load_state_dict(old.state_dict(),strict=False);assert not extra and all(k.startswith('lex.') for k in missing);freeze(m);frozen={k:v.clone() for k,v in old.state_dict().items()};r=random.Random(410095);o=torch.optim.AdamW(m.lex.parameters(),lr=.001,foreach=False)
    prior=json.loads((root/'output/benchmark.json').read_text());panels={k:[{a:v[a] for a in ('prompt','label','expected')} for v in p['new']['cases']] for k,p in prior['panels'].items()};tr=read(root/'output/train.jsonl');keys={g.normalize(v['prompt']) for v in tr};blocked={g.normalize(v['prompt']) for rr in panels.values() for v in rr}|{g.normalize(v['prompt']) for v in read(root/'output/selection.jsonl')}
    sa=['evaluate the addition of {a} and {b}','calculate the value of {a} increased by {b}'];ss=['evaluate the subtraction of {b} from {a}','calculate the value of {a} decreased by {b}'];sn=['explain the addition of {a} and {b}','give a clue rather than the answer for {a} minus {b}','check whether adding {a} and {b} produces an odd number','rephrase the instruction to subtract {b} from {a}']
    ta=['what numerical total is reached by combining {a} and {b}','state the answer when {a} is increased by {b}','how many altogether if {a} is joined with {b}','find the numerical value of the addition {a} + {b}'];ts=['what numerical remainder is left when {b} is taken from {a}','state the answer when {a} is decreased by {b}','how much is left if {b} is deducted from {a}','find the numerical value of the subtraction {a} - {b}'];tn=['give a hint about combining {a} and {b} without the answer','show how to write the addition of {a} and {b} without computing','explain why one would decrease {a} by {b}','describe the process of taking {b} from {a} without doing it','what is the parity of the total when {a} is joined with {b}','translate the request to deduct {b} from {a}','raise the difference of {a} and {b} to the second power','express the result of adding {a} and {b} in hexadecimal']
    sel=g.build(sa+ss,sn,410092,64,'select');test=g.build(ta+ts,tn,410093,64,'test');sel=[v for v in sel if g.normalize(v['prompt']) not in keys|blocked];sk={g.normalize(v['prompt']) for v in sel};test=[v for v in test if g.normalize(v['prompt']) not in keys|blocked|sk];tk={g.normalize(v['prompt']) for v in test};assert not(sk&tk or (sk|tk)&(keys|blocked) or keys&blocked);assert len(sel)>=256 and len(test)>=768
    for rr,plus in ((sel,sa),(test,ta)):
        for v in rr:v['expected']=str(v['a']+v['b'] if v['template'] in plus else v['a']-v['b']) if v['label'] else None
    x,f,ix=inputs(tr);m.eval();assert torch.equal(m(x[:16],f[:16]),old(x[:16]));
    with torch.no_grad():z=torch.cat([old(a) for a in x.split(128)])
    data=f[ix],z[ix],torch.tensor([v['label'] for v in tr]);stages=[]
    for i,lr in enumerate((.001,.0005,.0002),1):
        for pg in o.param_groups:pg['lr']=lr
        stat=train(m,o,r,data,200);step=i*200;cp=out/f'lex-step{step}.pt';g.save(cp,m,o,r,step);p=probs(m,sel);options=[(g.stats(sel,p,t),t) for t in (.5,.6,.7,.8,.9,.95,.97,.99,.995,.999,1.1)];s,t=max((v for v in options if v[0]['unsupported_accepted']==0),key=lambda v:(v[0]['supported_accepted'],-v[1]));stages.append({'step':step,'training':stat,'selection':s,'threshold':t});print(stages[-1],flush=True)
    best=max(stages,key=lambda v:(v['selection']['supported_accepted'],-v['step']));step=best['step'];th=best['threshold'];cp=out/f'lex-step{step}.pt';m,o,r,_=restore(cp);assert all(torch.equal(v,m.state_dict()[k]) for k,v in frozen.items());x,xo,xr,_=restore(cp);y,yo,yr,_=restore(cp);train(x,xo,xr,data,8);train(y,yo,yr,data,4);tmp=out/'recovery.pt';g.save(tmp,y,yo,yr,step+4);y,yo,yr,_=restore(tmp);train(y,yo,yr,data,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    parser,_,_,_=b.restore(base/'recovered-parser/parser-step1200.pt');core=Digit();core.load_state_dict(load_file(str(base/'digit-core/digit-fp32.safetensors')));pf=copy.deepcopy(parser.state_dict());cf=copy.deepcopy(core.state_dict());panels['fresh41']=test
    result={k:{'parent':h.evaluate(parser,core,v,probs(old,v,False),.5),'new':h.evaluate(parser,core,v,probs(m,v),th)} for k,v in panels.items()};assert equal(pf,parser.state_dict()) and equal(cf,core.state_dict())
    fp={k:v.detach().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'lex-fp32.safetensors'));assert equal(fp,load_file(str(out/'lex-fp32.safetensors')));q={};dq={}
    for k,v in fp.items():
        if v.ndim>=2:
            s=v.abs().amax(tuple(range(1,v.ndim)),keepdim=True).clamp_min(1e-8)/127;z=(v/s).round().clamp(-127,127).to(torch.int8);q[k+'.q']=z;q[k+'.scale']=s;dq[k]=z.float()*s
        else:q[k]=v;dq[k]=v
    save_file(q,str(out/'lex-int8.safetensors'));assert equal(q,load_file(str(out/'lex-int8.safetensors')));qm=Lexical();qm.load_state_dict(dq);int8={k:h.evaluate(parser,core,v,probs(qm,v),th) for k,v in panels.items()}
    report={'scope':'learned hashed lexical ngram residual; frozen ordered gate and numerical core; prior training only; synthetic evaluation','actual_updates':600,'selected_step':step,'threshold':th,'train_examples':len(tr),'train_templates':len(keys),'selection_examples':len(sel),'test_examples':len(test),'parameters':sum(p.numel() for p in m.parameters()),'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'stages':stages,'panels':result,'int8':int8,'recovery_bit_exact':True,'frozen_parent_exact':True,'parser_and_core_unchanged':True,'promotion':'blocked'}
    for n,rr in [('train',tr),('selection',sel),('test',test)]: (out/(n+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in rr))
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())));print(json.dumps({k:v for k,v in report.items() if k not in ('panels','int8')}|{'panels':{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in v.items()} for k,v in result.items()},'int8':{k:{a:b for a,b in v.items() if a!='cases'} for k,v in int8.items()}}),flush=True)
if __name__=='__main__':main()
