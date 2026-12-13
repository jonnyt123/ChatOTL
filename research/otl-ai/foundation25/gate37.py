"""Research-only intent gate. Frozen parser and learned digit core; independent gate.
Synthetic templates, not open-domain qualification. Structural checks are explicit.
"""
import json,hashlib,random,pathlib,sys,re,copy
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import bridge35 as b
import bridge36 as b36
from digit35 import Digit,predict,equal
TRAIN_POS=sum((b.TRAIN[i] for i in (0,1)),[])+['work out the sum of {a} and {b}','what is {a} with {b} added','what is left after removing {b} from {a}','compute {a} plus {b}','compute {a} minus {b}','how much is {a} less {b}','please calculate the difference between {a} and {b}']
TRAIN_NEG=b.TRAIN[2]+['find the quotient of {a} and {b}','find the product of {a} and {b}','which number is greater {a} or {b}','is {a} equal to {b}','square {a} and {b}','raise {a} to the power of {b}','calculate {a} / {b}','calculate {a} * {b}','do not add {a} and {b}','do not subtract {b} from {a}','repeat the words add {a} and {b}','explain the phrase {a} plus {b}','write a story about {a} and {b}','what is the ratio of {a} and {b}','round {a} to {b}','add {a} and {b} then multiply by 2','the date is {a} and the time is {b}','tell me whether {a} exceeds {b}','average {a} and {b}','convert {a} into base {b}','calculate {a}.{b} plus 1','add -{a} and {b}','{a} percent of {b}']
SEL_POS=sum((b.SELECT[i] for i in (0,1)),[])+['can you work out {a} plus {b}','please compute {a} minus {b}']
SEL_NEG=b.SELECT[2]+['what is the multiplication of {a} and {b}','which is smaller {a} or {b}','do not calculate {a} plus {b}','describe adding {a} and {b}','what is the average of {a} and {b}','how many times does {b} fit into {a}','subtract {a} and {b} then double the answer']
TEST_POS=['compute the sum when {b} is added to {a}','how much remains after taking {b} from {a}','can you calculate {a} + {b}','please work out {a} - {b}']
TEST_NEG=['do not work out {a} plus {b}','instead of adding {a} and {b} explain the method','what is the remainder of {a} divided by {b}','what is {a} multiplied by {b}','is the sum of {a} and {b} positive','write the expression {a} minus {b} without evaluating','how far apart are the numbers {a} and {b}','do {a} and {b} have the same parity','add {a} and {b} and divide by two','is {a} plus {b} an equation','how many digits are in {a} and {b}','compare the sum of {a} and {b} with zero','show a picture of {a} plus {b}','calculate {a} ** {b}','what is {a} modulo {b}','what is {a} divided by {b} plus one','add {a}.{b} to 1','please add -{a} to {b}','add {a} to {b} then subtract 5']
MAX=128
# Gate sees normalized character sequence, with each unsigned digit run masked.
def normalize(s):return re.sub(r'[0-9]+','#',s.casefold())
def encode(s):
    s=normalize(s);return [ord(c)+1 if ord(c)<128 else 129 for c in s[:MAX]]+[0]*max(0,MAX-len(s))
def structural(s):
    return len(s)<=MAX and s.isascii() and len(re.findall(r'\d+',s))==2 and not re.search(r'\d[.,]\d|(?<!\d)-\s*\d',s.replace(' - ',' minus ')) and len(b.tokens(s))<=b.MAX
class Gate(nn.Module):
    def __init__(self):
        super().__init__();self.e=nn.Embedding(130,24,padding_idx=0);self.convs=nn.ModuleList([nn.Conv1d(24,48,k,padding=k//2) for k in (3,5,7)]);self.out=nn.Sequential(nn.Linear(144,64),nn.GELU(),nn.Linear(64,2))
    def forward(self,x):
        z=self.e(x).transpose(1,2);mask=x[:,None,:]!=0
        return self.out(torch.cat([F.gelu(c(z)).masked_fill(~mask,-1e4).amax(-1) for c in self.convs],-1))
def build(pos,neg,seed,per,kind):
    r=random.Random(seed);rows=[]
    for label,templates in ((1,pos),(0,neg)):
        for t in templates:
            for _ in range(per):
                while True:
                    a=r.randrange(1,80) if kind!='test' else r.randrange(100,1000000000);c=r.randrange(1,a+1)
                    k=b.operand_split(a,c)
                    if (kind=='train' and k>=3) or (kind=='select' and k==2) or (kind=='test' and k<2):break
                rows.append({'prompt':t.format(a=a,b=c),'label':label,'template':t,'a':a,'b':c})
    return rows
@torch.no_grad()
def probabilities(m,rows):
    m.eval();return torch.cat([m(torch.tensor([encode(r['prompt']) for r in rows[i:i+128]])).softmax(-1)[:,1] for i in range(0,len(rows),128)]).tolist()
def train(m,o,r,data,steps):
    m.train();loss=[];xx,yy=data
    for _ in range(steps):
        idx=r.choices(range(len(xx)),k=64);x=xx[idx].clone();y=yy[idx];mask=torch.tensor([[r.random()<.025 for _ in range(MAX)] for _ in idx])&(x!=0);x[mask]=129
        o.zero_grad(set_to_none=True);l=F.cross_entropy(m(x),y);l.backward();o.step();loss.append(float(l.detach()))
    return {'updates':steps,'example_exposures':64*steps,'last_loss':sum(loss[-100:])/min(100,len(loss))}
def save(p,m,o,r,step):torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'sampler':r.getstate(),'step':step},p)
def restore(p):
    d=torch.load(p,weights_only=True,map_location='cpu');m=Gate();m.load_state_dict(d['model']);o=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['step']
def stats(rows,p,th):
    a=[v>=th and structural(r['prompt']) for r,v in zip(rows,p)];pos=sum(r['label'] for r in rows);neg=len(rows)-pos;tp=sum(v and r['label']==1 for r,v in zip(rows,a));fp=sum(v and r['label']==0 for r,v in zip(rows,a));return {'supported':pos,'unsupported':neg,'supported_accepted':tp,'unsupported_rejected':neg-fp,'unsupported_accepted':fp}
def main():
    p36,corepath,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(370091);torch.use_deterministic_algorithms(True)
    # Compare normalized forms, not just literal template strings.
    keys=lambda ts:{normalize(t.format(a=13,b=7)) for t in ts}
    assert not keys(TRAIN_POS+TRAIN_NEG)&keys(SEL_POS+SEL_NEG+TEST_POS+TEST_NEG)
    assert not keys(SEL_POS+SEL_NEG)&keys(TEST_POS+TEST_NEG)
    trainrows=build(TRAIN_POS,TRAIN_NEG,370092,80,'train');sel=build(SEL_POS,SEL_NEG,370093,64,'select');test=build(TEST_POS,TEST_NEG,370094,128,'test')
    for name,rr in [('train',trainrows),('selection',sel),('test',test)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in rr))
    data=torch.tensor([encode(v['prompt']) for v in trainrows]),torch.tensor([v['label'] for v in trainrows]);m=Gate();o=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False);r=random.Random(370095);stages=[]
    for i,lr in enumerate((.001,.0005,.0002),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,r,data,200);cp=out/f'gate-step{i*200}.pt';save(cp,m,o,r,i*200)
        p=probabilities(m,sel);candidates=[(stats(sel,p,t),t) for t in [.5,.6,.7,.8,.85,.9,.95,.97,.99,.995,.999,1.1]];eligible=[(s,t) for s,t in candidates if s['unsupported_accepted']==0];s,t=max(eligible,key=lambda v:(v[0]['supported_accepted'],-v[1]));stages.append({'step':i*200,'training':tr,'threshold':t,'selection':s});print(stages[-1],flush=True)
    best=max(stages,key=lambda v:(v['selection']['supported_accepted'],-v['step']));m,o,r,step=restore(out/f"gate-step{best['step']}.pt");th=best['threshold']
    x,xo,xr,_=restore(out/f'gate-step{step}.pt');y,yo,yr,_=restore(out/f'gate-step{step}.pt');train(x,xo,xr,data,8);train(y,yo,yr,data,4);tmp=out/'recovery.pt';save(tmp,y,yo,yr,step+4);y,yo,yr,_=restore(tmp);train(y,yo,yr,data,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    parser,_,_,_=b.restore(p36);core=Digit();core.load_state_dict(load_file(str(corepath)));frozen={k:v.clone() for k,v in core.state_dict().items()};pf={k:v.clone() for k,v in parser.state_dict().items()}
    # Use the original parser's constrained operand assignment; gate only controls acceptance.
    def full(rows):
        probs=probabilities(m,rows);rr=[dict(v,tags=[0]*len(b.tokens(v['prompt'])),op=2) for v in rows];valid=[i for i,v in enumerate(rows) if structural(v['prompt']) and probs[i]>=th];parsed=b36.parse(parser,[rr[i] for i in valid]);accepted={i:p for i,p in zip(valid,parsed) if p is not None};answers=dict(zip(accepted,predict(core,list(accepted.values()))));cases=[]
        for i,v in enumerate(rows):
            # Test label for supported templates is assigned by the original template provenance, not predicted output.
            t=v['template'];op=0 if t in (TEST_POS[0],TEST_POS[2]) else 1
            if 'op' in v:op=v['op']
            expected=str(v['a']+v['b'] if op==0 else v['a']-v['b']) if v['label'] else None
            cases.append({'prompt':v['prompt'],'expected':expected,'prediction':answers.get(i),'supported':bool(v['label']),'probability':probs[i]})
        return {'supported':sum(v['supported'] for v in cases),'unsupported':sum(not v['supported'] for v in cases),'supported_exact':sum(v['supported'] and v['prediction']==v['expected'] for v in cases),'unsupported_rejected':sum(not v['supported'] and v['prediction'] is None for v in cases),'cases':cases}
    regression=[]
    for k in (('heldout',350294,2),('range',350295,2),('length',350303,3),('length',350306,6),('length',350309,9)):
        for v in b.rows(k[1],1024,b.HELD,k[0],k[2]):regression.append(v|{'label':int(v['op']<2)})
    fp={k:v.detach().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'gate-fp32.safetensors'));assert equal(fp,load_file(str(out/'gate-fp32.safetensors')))
    report={'scope':'new synthetic template groups; frozen parser and digit core; explicit structural precheck and selection-only threshold; previously reported held templates are regression, not novel','updates':600,'selected_step':step,'train_examples':len(trainrows),'selection_examples':len(sel),'test_examples':len(test),'stages':stages,'threshold':th,'independent_gate':stats(test,probabilities(m,test),th),'independent_end_to_end':full(test),'old_regression':full(regression),'parser_unchanged':equal(pf,parser.state_dict()),'digit_unchanged':equal(frozen,core.state_dict()),'recovery_bit_exact':True,'promotion':'blocked'}
    assert report['parser_unchanged'] and report['digit_unchanged'];(out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in sorted(out.iterdir())))
    print(json.dumps({k:({a:b for a,b in v.items() if a!='cases'} if isinstance(v,dict) else v) for k,v in report.items()}),flush=True)
if __name__=='__main__':main()
