"""Independent lexical intent control; research only. Selection gate requires 50% supported acceptance and zero false accepts."""
import copy, hashlib, json, pathlib, random, re, sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import gate41 as old41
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
class Lexical(nn.Module):
    def __init__(self):
        super().__init__();self.lex=nn.Sequential(nn.Linear(D,64),nn.GELU(),nn.Linear(64,2));nn.init.zeros_(self.lex[-1].weight);nn.init.zeros_(self.lex[-1].bias)
    def forward(self,x,f):return self.lex(f)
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
    root,base,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(420094);torch.use_deterministic_algorithms(True)
    for line in (root/'PACKAGE_SHA256SUMS').read_text().splitlines():
        sha,n=line.split('  ',1);assert hashlib.sha256((root/n).read_bytes()).hexdigest()==sha
    old,_,_,_=old41.restore(root/'output/lex-step200.pt');old.eval();m=Lexical();freeze(m);r=random.Random(420095);o=torch.optim.AdamW(m.lex.parameters(),lr=.001,foreach=False)
    prior=json.loads((root/'output/benchmark.json').read_text());panels={k:[{a:v[a] for a in ('prompt','label','expected')} for v in p['new']['cases']] for k,p in prior['panels'].items()};tr=read(root/'output/train.jsonl');keys={g.normalize(v['prompt']) for v in tr};blocked={g.normalize(v['prompt']) for rr in panels.values() for v in rr}|{g.normalize(v['prompt']) for v in read(root/'output/selection.jsonl')}
    sa=['supply the computed total of {a} and {b}','return the number obtained by adding {a} and {b}'];ss=['supply the computed remainder of {a} minus {b}','return the number obtained by subtracting {b} from {a}'];sn=['paraphrase the command to add {a} and {b}','explain how subtraction of {b} from {a} works without answering','classify the result of {a} plus {b} as even or odd','give a similar problem to {a} minus {b}']
    ta=['report the final sum produced by {a} and {b}','calculate the combined value of {a} and {b}','give the computed answer to the addition {a} plus {b}'];ts=['report the final difference produced by {a} minus {b}','calculate what remains once {b} has been subtracted from {a}','give the computed answer to the subtraction {a} minus {b}'];tn=['turn the request to add {a} and {b} into a sentence','outline a way to subtract {b} from {a} without stating the result','say whether the total of {a} and {b} is divisible by two','give the answer in base sixteen after adding {a} and {b}','write a lesson about {a} minus {b}','is it reasonable to subtract {b} from {a}']
    pos=['supply the sum for {a} plus {b}','supply the difference for {a} minus {b}','give the numerical answer for adding {a} to {b}','give the numerical answer for subtracting {b} from {a}','combine the amounts {a} and {b} into a total','take away {b} from the amount {a} and report what is left','what amount results from {a} plus {b}','what amount results from {a} minus {b}','find the final value after adding {b} to {a}','find the final value after subtracting {b} from {a}']
    neg=[pre+t for pre in ['discuss the wording of: ','without solving, describe: ','cite this instruction: ','is the following request grammatical: ','teach the procedure for: ','provide an example similar to: '] for t in pos]+[t+s for s in [' without revealing the number',' and report whether the outcome is odd',' and convert the outcome to binary',' but only name the operation'] for t in pos]
    new=[v for v in g.build(pos,neg,420091,16,'train') if g.normalize(v['prompt']) not in keys|blocked];tr+=new;keys={g.normalize(v['prompt']) for v in tr}
    sel=g.build(sa+ss,sn,420092,64,'select');test=g.build(ta+ts,tn,420093,64,'test');sel=[v for v in sel if g.normalize(v['prompt']) not in keys|blocked];sk={g.normalize(v['prompt']) for v in sel};test=[v for v in test if g.normalize(v['prompt']) not in keys|blocked|sk];tk={g.normalize(v['prompt']) for v in test};assert not(sk&tk or (sk|tk)&(keys|blocked) or keys&blocked);assert len(sel)>=256 and len(test)>=768
    for rr,plus in ((sel,sa),(test,ta)):
        for v in rr:v['expected']=str(v['a']+v['b'] if v['template'] in plus else v['a']-v['b']) if v['label'] else None
    unique={g.normalize(v['prompt']):v for v in tr};assert all(unique[g.normalize(v['prompt'])]['label']==v['label'] for v in tr);rr=list(unique.values());x,f,ix=inputs(rr);z=torch.zeros(len(rr),2);data=f[ix],z,torch.tensor([v['label'] for v in rr]);stages=[]
    for i,lr in enumerate((.001,.0005,.0002),1):
        for pg in o.param_groups:pg['lr']=lr
        stat=train(m,o,r,data,200);step=i*200;cp=out/f'lex-step{step}.pt';g.save(cp,m,o,r,step);p=probs(m,sel);options=[(g.stats(sel,p,t),t) for t in (.5,.6,.7,.8,.9,.95,.97,.99,.995,.999,1.1)];s,t=max((v for v in options if v[0]['unsupported_accepted']==0),key=lambda v:(v[0]['supported_accepted'],-v[1]));stages.append({'step':step,'training':stat,'selection':s,'threshold':t});print(stages[-1],flush=True)
    best=max(stages,key=lambda v:(v['selection']['supported_accepted'],-v['step']));step=best['step'];th=best['threshold'];cp=out/f'lex-step{step}.pt';m,o,r,_=restore(cp);x,xo,xr,_=restore(cp);y,yo,yr,_=restore(cp);train(x,xo,xr,data,8);train(y,yo,yr,data,4);tmp=out/'recovery.pt';g.save(tmp,y,yo,yr,step+4);y,yo,yr,_=restore(tmp);train(y,yo,yr,data,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    parser,_,_,_=b.restore(base/'recovered-parser/parser-step1200.pt');core=Digit();core.load_state_dict(load_file(str(base/'digit-core/digit-fp32.safetensors')));pf=copy.deepcopy(parser.state_dict());cf=copy.deepcopy(core.state_dict());panels['fresh42']=test
    result={k:{'parent':h.evaluate(parser,core,v,old41.probs(old,v),prior['threshold']),'new':h.evaluate(parser,core,v,probs(m,v),th)} for k,v in panels.items()};assert equal(pf,parser.state_dict()) and equal(cf,core.state_dict())
    fp={k:v.detach().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'lex-fp32.safetensors'));assert equal(fp,load_file(str(out/'lex-fp32.safetensors')));q={};dq={}
    for k,v in fp.items():
        if v.ndim>=2:
            s=v.abs().amax(tuple(range(1,v.ndim)),keepdim=True).clamp_min(1e-8)/127;z=(v/s).round().clamp(-127,127).to(torch.int8);q[k+'.q']=z;q[k+'.scale']=s;dq[k]=z.float()*s
        else:q[k]=v;dq[k]=v
    save_file(q,str(out/'lex-int8.safetensors'));assert equal(q,load_file(str(out/'lex-int8.safetensors')));qm=Lexical();qm.load_state_dict(dq);int8={k:h.evaluate(parser,core,v,probs(qm,v),th) for k,v in panels.items()}
    report={'scope':'independently trained lexical gate; additional contrastive templates, frozen parser and digit core; synthetic evaluation','actual_updates':600,'selected_step':step,'threshold':th,'new_examples':len(new),'train_examples':len(tr),'selection_gate_passed':best['selection']['supported_accepted']>=.5*best['selection']['supported'],'train_templates':len(keys),'selection_examples':len(sel),'test_examples':len(test),'parameters':sum(p.numel() for p in m.parameters()),'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'stages':stages,'panels':result,'int8':int8,'recovery_bit_exact':True,'parser_and_core_unchanged':True,'promotion':'blocked'}
    for n,rr in [('train',tr),('selection',sel),('test',test)]: (out/(n+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in rr))
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())));print(json.dumps({k:v for k,v in report.items() if k not in ('panels','int8')}|{'panels':{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in v.items()} for k,v in result.items()},'int8':{k:{a:b for a,b in v.items() if a!='cases'} for k,v in int8.items()}}),flush=True)
if __name__=='__main__':main()
