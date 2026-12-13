"""Hard-negative intent continuation. Original test templates remain excluded."""
import hashlib,json,pathlib,random,sys,copy
import torch
from safetensors.torch import load_file,save_file
import gate37 as g
import bridge35 as b
import bridge36 as b36
from digit35 import Digit,predict,equal
P=['kindly ','quickly ','please help me ','for practice, ']
N=['quote the request: ','without answering, restate: ','ignore this instruction: ','is it possible to ','describe how to ','translate to french: ','check the wording of ','why would someone say ','do not solve: ']
S=[' without giving an answer',' as a quotation',' and then square the result',' in a fictional dialogue',' but do not evaluate',' and compare with the product',' as a question to ask later']
SEL_POS=['could you compute {a} + {b} for me','determine {a} minus {b}','add together {a} and {b}','remove {b} from {a} and give the result']
SEL_NEG=['quote the following: add {a} and {b}','explain rather than solve {a} minus {b}','check whether {a} plus {b} is even','write a question involving {a} plus {b}','calculate {a} multiplied by {b}','should i add {a} and {b}','find the mean of {a} and {b}','calculate {a} minus {b} and double it']
TEST_POS=['return the result of adding {b} to {a}','evaluate {a} - {b}','give only {a} plus {b}','what remains when {b} is removed from {a}','please find the sum of {b} and {a}','what is the result of subtracting {b} from {a}']
TEST_NEG=['say the sentence add {a} and {b}','can you explain what adding {a} to {b} means','does {a} minus {b} exceed zero','without performing it, show {a} plus {b}','tell me if i should subtract {b} from {a}','add {a} and {b} and report the parity','what are the factors of {a} and {b}','give the larger of {a} and {b}','write {a} plus {b} in spanish','find the gcd of {a} and {b}','instead of solving {a} minus {b}, repeat it','subtract {b} from {a} then halve the result','do you know how to add {a} and {b}','compute {a} raised to {b}','identify the operator in {a} plus {b}','why is {a} plus {b} used here','add {a} and {b} unless they are equal','could {a} and {b} be consecutive']
def shape(t):return g.normalize(t.format(a=73,b=29))
def data():
    old={shape(t) for t in g.SEL_POS+g.SEL_NEG+g.TEST_POS+g.TEST_NEG+sum(b.HELD.values(),[])}
    sel={shape(t) for t in SEL_POS+SEL_NEG};test={shape(t) for t in TEST_POS+TEST_NEG};assert not sel&test and not (sel|test)&old
    def uniq(ts):return list({shape(t):t for t in ts if shape(t) not in old|sel|test}.values())
    pos=uniq(g.TRAIN_POS+[p+t for p in P for t in g.TRAIN_POS]+[t+s for t in g.TRAIN_POS for s in [' please',' now',' for me',' as a number',' only']]);neg=uniq(g.TRAIN_NEG+[p+t for p in N for t in g.TRAIN_POS]+[t+s for t in g.TRAIN_POS for s in S]);assert not set(map(shape,pos))&set(map(shape,neg))
    return g.build(pos,neg,380091,12,'train'),g.build(SEL_POS,SEL_NEG,380092,48,'select'),g.build(TEST_POS,TEST_NEG,380093,64,'test')
@torch.no_grad()
def evaluate(parser,core,rows,p,th):
    ids=[i for i,v in enumerate(rows) if g.structural(v['prompt']) and p[i]>=th];rr=[dict(prompt=rows[i]['prompt'],tags=[0]*len(b.tokens(rows[i]['prompt'])),op=2) for i in ids];parsed=b36.parse(parser,rr);accepted={i:v for i,v in zip(ids,parsed) if v is not None};answers=dict(zip(accepted,predict(core,list(accepted.values()))));cases=[dict(v,prediction=answers.get(i),probability=p[i]) for i,v in enumerate(rows)];return {'supported':sum(v['label'] for v in cases),'unsupported':sum(not v['label'] for v in cases),'supported_exact':sum(v['label'] and v['prediction']==v['expected'] for v in cases),'unsupported_rejected':sum(not v['label'] and v['prediction'] is None for v in cases),'wrong_supported':sum(v['label'] and v['prediction'] is not None and v['prediction']!=v['expected'] for v in cases),'cases':cases}
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(380094);torch.use_deterministic_algorithms(True)
    tr,sel,test=data();dataset=torch.tensor([g.encode(v['prompt']) for v in tr]),torch.tensor([v['label'] for v in tr]);m,o,r,start=g.restore(root/'output/gate-step200.pt');assert start==200;stages=[]
    for i,lr in enumerate((.0005,.00025,.0001),1):
        for pg in o.param_groups:pg['lr']=lr
        stats=g.train(m,o,r,dataset,200);cp=out/f'gate-step{start+i*200}.pt';g.save(cp,m,o,r,start+i*200);p=g.probabilities(m,sel);opts=[(g.stats(sel,p,t),t) for t in (.5,.7,.8,.9,.95,.97,.99,.995,.999,1.1)];eligible=[(s,t) for s,t in opts if s['unsupported_accepted']==0];s,t=max(eligible,key=lambda v:(v[0]['supported_accepted'],-v[1]));stages.append(dict(step=start+i*200,training=stats,selection=s,threshold=t));print(stages[-1],flush=True)
    best=max(stages,key=lambda s:(s['selection']['supported_accepted'],-s['step']));cp=out/f"gate-step{best['step']}.pt";m,o,r,step=g.restore(cp);th=best['threshold'];x,xo,xr,_=g.restore(cp);y,yo,yr,_=g.restore(cp);g.train(x,xo,xr,dataset,8);g.train(y,yo,yr,dataset,4);tmp=out/'recovery.pt';g.save(tmp,y,yo,yr,step+4);y,yo,yr,_=g.restore(tmp);g.train(y,yo,yr,dataset,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    parser,_,_,_=b.restore(root/'recovered-parser/parser-step1200.pt');core=Digit();core.load_state_dict(load_file(str(root/'digit-core/digit-fp32.safetensors')));pf=copy.deepcopy(parser.state_dict());cf=copy.deepcopy(core.state_dict());oldgate,_,_,_=g.restore(root/'output/gate-step200.pt')
    archived=json.loads((root/'output/exact-archive-regression.json').read_text())['cases'];arch=[{'prompt':v['prompt'],'label':int(not v['unsupported']),'expected':v['expected']} for v in archived];old=json.loads((root/'output/benchmark.json').read_text())['independent_end_to_end']['cases'];old=[{'prompt':v['prompt'],'label':int(v['supported']),'expected':v['expected']} for v in old]
    for v in test:
        op=0 if v['template'] in (TEST_POS[0],TEST_POS[2],TEST_POS[4]) else 1;v['expected']=str(v['a']+v['b'] if op==0 else v['a']-v['b']) if v['label'] else None
    report={'scope':'new synthetic normalized-template-disjoint test; prior panels regression only; no open-domain claim','updates':600,'parameters':sum(p.numel() for p in m.parameters()),'train_examples':len(tr),'train_templates':len({v['template'] for v in tr}),'selection_examples':len(sel),'test_examples':len(test),'threshold':th,'selected_step':step,'stages':stages,'recovery_bit_exact':True,'panels':{},'promotion':'blocked'}
    for name,rows in [('archive',arch),('prior_independent',old),('new_independent',test)]:report['panels'][name]={'new':evaluate(parser,core,rows,g.probabilities(m,rows),th),'prior':evaluate(parser,core,rows,g.probabilities(oldgate,rows),.7)}
    assert equal(pf,parser.state_dict()) and equal(cf,core.state_dict());report['parser_and_core_unchanged']=True
    fp={k:v.detach().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'gate-fp32.safetensors'));assert equal(fp,load_file(str(out/'gate-fp32.safetensors')))
    for name,rr in [('train',tr),('selection',sel),('test',test)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in rr))
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in sorted(out.iterdir())))
    print(json.dumps({k:v for k,v in report.items() if k!='panels'}|{'panels':{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in v.items()} for k,v in report['panels'].items()}}),flush=True)
if __name__=='__main__':main()
