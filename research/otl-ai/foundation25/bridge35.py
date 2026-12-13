"""Isolated learned natural-language arithmetic parser + learned digit core.
Lexing identifies word/number tokens only. A neural tagger chooses operands and operation.
The digit model performs the learned column transitions. No production integration.
"""
import hashlib,json,pathlib,random,re,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from digit35 import Digit,predict,equal
TRAIN={0:['add {a} and {b}','what is {a} plus {b}','calculate {a} + {b}','find the sum of {a} and {b}','please add {b} to {a}','give me the total of {a} and {b}'],1:['subtract {b} from {a}','what is {a} minus {b}','calculate {a} - {b}','take {b} away from {a}','find the difference of {a} and {b}','reduce {a} by {b}'],2:['multiply {a} by {b}','divide {a} by {b}','what is {a} times {b}','compare {a} and {b}','the numbers are {a} and {b}','is {a} greater than {b}']}
SELECT={0:['give the sum of {a} plus {b}','could you add {b} to {a}'],1:['please subtract {b} from {a}','give the difference of {a} minus {b}'],2:['what is {a} divided by {b}','list the numbers {a} and {b}']}
HELD={0:['what do you get if you add {b} to {a}','find {a} plus {b} please','what is the total when you add {a} and {b}','tell me the sum of {a} and {b}'],1:['what do you get if you subtract {b} from {a}','find {a} minus {b} please','tell me the result when you take {b} away from {a}','what remains if you reduce {a} by {b}'],2:['tell me the product of {a} and {b}','what do you get if you multiply {a} by {b}','please compare the numbers {a} and {b}','tell me which is larger {a} or {b}']}
LEX=re.compile(r'[a-z]+|[0-9]+|[^\w\s]',re.ASCII)
MAX=32

def tokens(s):return LEX.findall(s.casefold())
def vocabulary():
    words=sorted({w for rr in TRAIN.values() for t in rr for w in tokens(t.format(a=123,b=456)) if not w.isdigit()})
    return {w:i+3 for i,w in enumerate(words)}|{'<pad>':0,'<unk>':1,'<num>':2}
VOC=vocabulary()

def make_row(op,a,b,t):
    # Training target uses placeholder provenance rather than textual number equality.
    template=t.replace('{a}','zzoperanda').replace('{b}','zzoperandb');mark=tokens(template);text=t.format(a=a,b=b);parts=tokens(text)
    assert len(parts)==len(mark) and len(parts)<=MAX
    tags=[1 if v=='zzoperanda' and op<2 else 2 if v=='zzoperandb' and op<2 else 0 for v in mark]
    return {'prompt':text,'op':op,'a':a,'b':b,'tags':tags,'template':t}

def operand_split(a,b):return int(hashlib.sha256(f'{a}:{b}'.encode()).hexdigest()[:8],16)%10

def rows(seed,n,templates,kind,length=2):
    r=random.Random(seed);out=[];seen=set();attempt=0
    while len(out)<n:
        attempt+=1;assert attempt<1000000
        op=r.randrange(3)
        if kind=='range':a=r.randrange(80,100);b=r.randrange(a+1)
        elif length>2:a=r.randrange(10**(length-1),10**length);b=r.randrange(a+1)
        else:
            a=r.randrange(80);b=r.randrange(a+1);k=operand_split(a,b)
            if kind=='train' and k<3 or kind=='select' and k!=2 or kind=='held' and k>=2:continue
        t=r.choice(templates[op]);v=make_row(op,a,b,t)
        if v['prompt'] in seen:continue
        seen.add(v['prompt']);out.append(v)
    return out

def encode(rr):
    xx=[];yy=[];oo=[];lengths=[]
    for r in rr:
        tt=tokens(r['prompt']);x=[2 if w.isdigit() else VOC.get(w,1) for w in tt];assert len(x)<=MAX
        xx.append(x+[0]*(MAX-len(x)));yy.append(r['tags']+[-100]*(MAX-len(x)));oo.append(r['op']);lengths.append(len(x))
    return torch.tensor(xx),torch.tensor(yy),torch.tensor(oo),torch.tensor(lengths)

class Parser(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Embedding(len(VOC),48,padding_idx=0);self.rnn=nn.GRU(48,48,batch_first=True,bidirectional=True);self.tag=nn.Linear(96,3);self.operation=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Linear(48,3))
    def forward(self,x,length):
        z=nn.utils.rnn.pack_padded_sequence(self.embed(x),length.cpu(),batch_first=True,enforce_sorted=False);z,_=self.rnn(z);z,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1]);pooled=z.sum(1)/length[:,None];return self.tag(z),self.operation(pooled)

def train(m,o,data,r,steps):
    m.train();losses=[]
    for _ in range(steps):
        ids=r.choices(range(len(data[0])),k=64);x,t,p,l=[z[ids] for z in data];o.zero_grad(set_to_none=True);a,b=m(x,l);loss=F.cross_entropy(a.reshape(-1,3),t.flatten(),ignore_index=-100)+F.cross_entropy(b,p);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step();losses.append(float(loss.detach()))
    return {'updates':steps,'example_exposures':steps*64,'last_loss':sum(losses[-100:])/min(100,len(losses))}

@torch.no_grad()
def parse(m,rr):
    m.eval();out=[]
    for j in range(0,len(rr),128):
        batch=rr[j:j+128];x,_,_,l=encode(batch);a,b=m(x,l);tags=a.argmax(-1).tolist();ops=b.argmax(-1).tolist()
        for row,t,op in zip(batch,tags,ops):
            tt=tokens(row['prompt']);a1=[w for w,g in zip(tt,t) if g==1];b1=[w for w,g in zip(tt,t) if g==2]
            if op==2 or len(a1)!=1 or len(b1)!=1 or not a1[0].isdigit() or not b1[0].isdigit():out.append(None);continue
            aa,bb=int(a1[0]),int(b1[0]);out.append((op,aa,bb) if op==0 or aa>=bb else None)
    return out

def assess(m,core,rr):
    parsed=parse(m,rr);valid=[v for v in parsed if v is not None];pred=iter(predict(core,valid));cases=[]
    for r,v in zip(rr,parsed):
        p=next(pred) if v is not None else None;t=None if r['op']==2 else str(r['a']+r['b'] if r['op']==0 else r['a']-r['b']);expected=None if r['op']==2 else (r['op'],r['a'],r['b'])
        cases.append({'prompt':r['prompt'],'expected':t,'prediction':p,'parse_exact':v==expected,'end_to_end_exact':p==t,'unsupported':r['op']==2,'rejected':v is None})
    supported=[c for c in cases if not c['unsupported']];unsupported=[c for c in cases if c['unsupported']]
    return {'total':len(cases),'supported':len(supported),'unsupported':len(unsupported),'parse_exact':sum(c['parse_exact'] for c in cases),'supported_exact':sum(c['end_to_end_exact'] for c in supported),'unsupported_rejected':sum(c['rejected'] for c in unsupported),'cases':cases}

def save(p,m,o,r,step):torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'sampler':r.getstate(),'step':step,'vocab':VOC},p)
def restore(p):
    d=torch.load(p,map_location='cpu',weights_only=True);assert d['vocab']==VOC;m=Parser();m.load_state_dict(d['model']);o=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);o.load_state_dict(d['optimizer']);r=random.Random();r.setstate(d['sampler']);return m,o,r,d['step']
def main():
    corepath,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(350291);torch.use_deterministic_algorithms(True)
    core=Digit();core.load_state_dict(load_file(str(corepath)));core.eval()
    trainrows=rows(350292,6000,TRAIN,'train');select=rows(350293,512,SELECT,'select');test={'heldout':rows(350294,1024,HELD,'held'),'range':rows(350295,1024,HELD,'range')};test.update({f'{n}_digit':rows(350300+n,1024,HELD,'length',n) for n in (3,6,9)})
    keys=lambda rr:{(v['a'],v['b']) for v in rr}
    assert not keys(trainrows)&keys(select) and not keys(trainrows)&keys(test['heldout']) and not keys(select)&keys(test['heldout'])
    assert not {v['template'] for v in trainrows}&{v['template'] for v in select+test['heldout']}
    data=encode(trainrows);m=Parser();o=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);r=random.Random(350296);stages=[]
    for i,lr in enumerate((.003,.001,.0005),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,data,r,200);step=200*i;cp=out/f'parser-step{step}.pt';save(cp,m,o,r,step);sel=assess(m,core,select);stages.append({'step':step,'training':tr,'selection':{k:v for k,v in sel.items() if k!='cases'},'checkpoint':cp.name})
    best=max(stages,key=lambda v:(v['selection']['supported_exact']+v['selection']['unsupported_rejected'],v['step']));cp=out/best['checkpoint'];m,o,r,step=restore(cp)
    x,xo,xr,_=restore(cp);y,yo,yr,_=restore(cp);train(x,xo,data,xr,8);train(y,yo,data,yr,4);tmp=out/'recovery.pt';save(tmp,y,yo,yr,step+4);y,yo,yr,_=restore(tmp);train(y,yo,data,yr,4);tmp.unlink();assert equal(x.state_dict(),y.state_dict()) and equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    fp={k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()};save_file(fp,str(out/'parser-fp32.safetensors'));assert equal(fp,load_file(str(out/'parser-fp32.safetensors')))
    (out/'vocab.json').write_text(json.dumps(VOC,sort_keys=True,indent=2)+'\n');(out/'train.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in trainrows))
    report={'scope':'synthetic English template-held-out addition/subtraction, learned operand tags and operation classification, verified digit core; no claim of open-domain language competence or robust unsupported-intent rejection','parameters':sum(p.numel() for p in m.parameters()),'actual_updates':600,'selected_step':step,'train_examples':len(trainrows),'training_templates':sum(map(len,TRAIN.values())),'heldout_templates':sum(map(len,HELD.values())),'operand_and_template_disjoint_current_batch':True,'core_sha256':hashlib.sha256(corepath.read_bytes()).hexdigest(),'stages':stages,'final':{k:assess(m,core,v) for k,v in test.items()},'recovery_bit_exact':True,'promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())))
    print('F35_BRIDGE_RESULT',json.dumps({k:v for k,v in report.items() if k!='final'}|{'final':{k:{n:d for n,d in v.items() if n!='cases'} for k,v in report['final'].items()}}),flush=True)
if __name__=='__main__':main()
