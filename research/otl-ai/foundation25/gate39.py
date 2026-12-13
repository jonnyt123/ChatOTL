"""Balanced template-disjoint intent continuation; prior tests excluded. Research only."""
import copy, hashlib, json, pathlib, random, sys
import torch
from safetensors.torch import load_file,save_file
import gate37 as g
import gate38 as h
import bridge35 as b
from digit35 import Digit,equal

# Labels describe a single supported calculation, not merely presence of an operator.
ADD=['evaluate the addition of {a} and {b}','calculate the combined amount of {a} and {b}','how many altogether if you have {a} and {b}','compute the numerical sum of {a} and {b}','find the amount after adding {b} to {a}','give the answer to {a} + {b}','what does {a} plus {b} equal','perform the addition {a} plus {b}']
SUB=['evaluate the subtraction of {b} from {a}','calculate the amount remaining after subtracting {b} from {a}','compute the numerical difference of {a} and {b}','find the amount after taking {b} from {a}','give the answer to {a} - {b}','what does {a} minus {b} equal','perform the subtraction {a} minus {b}','how much is left when {b} is taken from {a}']
SADD=['find the combined total when {b} joins {a}','give the numerical value of {a} plus {b}','perform {a} + {b}']
SSUB=['give the numerical value of {a} minus {b}','perform {a} - {b}','calculate the quantity left after removing {b} from {a}']
SNEG=['define the operation in {a} plus {b}','rewrite the expression {a} minus {b} in words','state whether adding {a} and {b} changes parity','calculate the median of {a} and {b}','calculate {a} plus {b} and express it as a percentage','does the number {a} contain the digits {b}']
TADD=['obtain the sum of {a} and {b}','give me the numerical answer when {b} is added to {a}','work out the total amount of {a} plus {b}','how much do {a} and {b} make together']
TSUB=['obtain the difference between {a} and {b}','give me the numerical answer when {b} is taken away from {a}','work out the amount remaining when {b} is deducted from {a}','how much is {a} after a decrease of {b}']
TNEG=['turn {a} plus {b} into a word problem','is subtracting {b} from {a} the correct approach','read aloud {a} minus {b}','find the square root of the sum of {a} and {b}','give the sum of {a} and {b} in binary','calculate {a} plus {b} then tell me if it is prime','tell me what the addition sign means in {a} + {b}','write a function that adds {a} and {b}','estimate how many times {b} goes into {a}','calculate the absolute ratio of {a} and {b}','find the common divisors of {a} and {b}','do not give the answer to {a} minus {b}']
def shape(t):return h.shape(t)
def read(p):return [json.loads(l) for l in p.open()]
def setup(root):
    previous=json.loads((root/'output/benchmark.json').read_text())
    blocked={g.normalize(v['prompt']) for panel in previous['panels'].values() for v in panel['new']['cases']}
    blocked|={g.normalize(v['prompt']) for v in read(root/'output/selection.jsonl')}
    oldtrain=read(root/'output/train.jsonl');oldshapes={g.normalize(v['prompt']) for v in oldtrain}
    sets=[ADD+SUB,SADD+SSUB+SNEG,TADD+TSUB+TNEG];keys=[set(map(shape,v)) for v in sets]
    assert all(not k&blocked for k in keys);assert all(not keys[i]&keys[j] for i in range(3) for j in range(i));assert not (keys[1]|keys[2])&oldshapes
    pos=list(dict.fromkeys(ADD+SUB+[p+t for p in ['please ','kindly ','for this calculation, '] for t in ADD+SUB]+[t+s for t in ADD+SUB for s in [' please',' now',' as a decimal number']]))
    neg=list(dict.fromkeys([p+t for p in ['describe the meaning of ','write a lesson about ','quote without evaluating: ','explain the method for ','make a quiz asking: ','translate the request: '] for t in ADD+SUB]+[t+s for t in ADD+SUB for s in [' then take the square root',' and say whether it is odd',' but only explain the process',' in hexadecimal',' then multiply the answer by itself']]))
    tr=oldtrain+g.build([v for v in pos if shape(v) not in blocked|keys[1]|keys[2]],[v for v in neg if shape(v) not in blocked|keys[1]|keys[2]],390091,12,'train')
    sel=g.build(SADD+SSUB,SNEG,390092,64,'select');test=g.build(TADD+TSUB,TNEG,390093,64,'test')
    for rr,plus in [(sel,SADD),(test,TADD)]:
        for v in rr:v['expected']=str(v['a']+v['b'] if v['template'] in plus else v['a']-v['b']) if v['label'] else None
    sk={g.normalize(v['prompt']) for v in sel};tk={g.normalize(v['prompt']) for v in test};trkey={g.normalize(v['prompt']) for v in tr}
    assert not (trkey&sk or trkey&tk or sk&tk or trkey&blocked)
    return tr,sel,test,previous

def train(m,o,r,d,steps):
    xx,yy=d;indices=[[i for i,y in enumerate(yy.tolist()) if y==k] for k in (0,1)];m.train();losses=[]
    for _ in range(steps):
        ids=r.choices(indices[0],k=32)+r.choices(indices[1],k=32);r.shuffle(ids);x=xx[ids].clone();y=yy[ids]
        # Mask only non-padding characters; deterministic RNG.
        mask=torch.tensor([[r.random()<.015 for _ in range(g.MAX)] for _ in ids])&(x!=0);x[mask]=129
        o.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(m(x),y);assert torch.isfinite(loss);loss.backward();o.step();losses.append(float(loss.detach()))
    return {'updates':steps,'example_exposures':steps*64,'last_loss':sum(losses[-100:])/min(100,len(losses))}

def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(390094);torch.use_deterministic_algorithms(True)
    for line in (root/'PACKAGE_SHA256SUMS').read_text().splitlines():
        sha,name=line.split('  ',1);assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    tr,sel,test,previous=setup(root);data=torch.tensor([g.encode(v['prompt']) for v in tr]),torch.tensor([v['label'] for v in tr]);m,o,r,start=g.restore(root/'output/gate-step400.pt');assert start==400 and equal(m.state_dict(),load_file(str(root/'output/gate-fp32.safetensors')))
    prior=copy.deepcopy(m);parser,_,_,_=b.restore(root/'recovered-parser/parser-step1200.pt');core=Digit();core.load_state_dict(load_file(str(root/'digit-core/digit-fp32.safetensors')));pf=copy.deepcopy(parser.state_dict());cf=copy.deepcopy(core.state_dict());stages=[]
    for i,lr in enumerate((.0003,.00015,.000075),1):
        for pg in o.param_groups:pg['lr']=lr
        stats=train(m,o,r,data,200);step=start+i*200;cp=out/f'gate-step{step}.pt';g.save(cp,m,o,r,step);p=g.probabilities(m,sel);opts=[(g.stats(sel,p,t),t) for t in (.5,.6,.7,.8,.9,.95,.97,.99,.995,.999,1.1)];eligible=[(s,t) for s,t in opts if s['unsupported_accepted']==0];s,t=max(eligible,key=lambda v:(v[0]['supported_accepted'],-v[1]));stages.append(dict(step=step,training=stats,selection=s,threshold=t));print(stages[-1],flush=True)
    best=max(stages,key=lambda s:(s['selection']['supported_accepted'],-s['step']));cp=out/f"gate-step{best['step']}.pt";m,o,r,step=g.restore(cp);th=best['threshold']
    x,xo,xr,_=g.restore(cp);y,yo,yr,_=g.restore(cp);train(x,xo,xr,data,8);train(y,yo,yr,data,4);tmp=out/'recovery.pt';g.save(tmp,y,yo,yr,step+4);y,yo,yr,_=g.restore(tmp);train(y,yo,yr,data,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    panels={k:[{a:v[a] for a in ('prompt','label','expected')} for v in p['new']['cases']] for k,p in previous['panels'].items()};panels['fresh39']=test
    result={k:{'parent':h.evaluate(parser,core,v,g.probabilities(prior,v),.7),'new':h.evaluate(parser,core,v,g.probabilities(m,v),th)} for k,v in panels.items()}
    assert equal(pf,parser.state_dict()) and equal(cf,core.state_dict());fp={k:v.detach().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'gate-fp32.safetensors'));assert equal(fp,load_file(str(out/'gate-fp32.safetensors')))
    report={'scope':'balanced synthetic template continuation; original tests excluded from training and selection; new held-out wording synthetic only','actual_updates':600,'selected_step':step,'threshold':th,'train_examples':len(tr),'train_templates':len({g.normalize(v['prompt']) for v in tr}),'selection_examples':len(sel),'test_examples':len(test),'stages':stages,'panels':result,'recovery_bit_exact':True,'parser_and_core_unchanged':True,'promotion':'blocked'}
    for n,rr in [('train',tr),('selection',sel),('test',test)]: (out/(n+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in rr))
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in sorted(out.iterdir())))
    print(json.dumps({k:v for k,v in report.items() if k!='panels'}|{'panels':{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in v.items()} for k,v in result.items()}}),flush=True)
if __name__=='__main__':main()
