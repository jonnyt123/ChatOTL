"""Separate byte-level neural copy decoder on frozen stronger response model.
No rule-based span selection, no answer positions at inference. Byte boundary
supervision removes BPE merge ambiguity; this is a specialized interface.
"""
import argparse,copy,json,pathlib,random,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation23'))
import response as aligned
p=aligned.p;tc=p.tc;rc=p.rc;t=p.t
from fresh25 import fresh
PAD,BOS,EOS=256,257,258
N,M=192,24
class ByteResponse(p.Response):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.byte_embed=nn.Embedding(259,64)
        self.byte_pos=nn.Embedding(N,64)
        self.byte_encoder=nn.GRU(64,96,bidirectional=True,batch_first=True)
        self.byte_init=nn.Linear(192,128)
        self.byte_decoder=nn.GRU(64,128,batch_first=True)
        self.byte_q=nn.Linear(128,96,bias=False);self.byte_k=nn.Linear(192,96,bias=False)
        self.byte_out=nn.Linear(320,259);self.byte_gate=nn.Linear(320,1)
    def byte_encode(self,x):
        valid=x!=PAD;length=valid.sum(1)
        z=self.byte_embed(x)+self.byte_pos(torch.arange(x.shape[1]))
        z,_=self.byte_encoder(nn.utils.rnn.pack_padded_sequence(z,length.cpu(),batch_first=True,enforce_sorted=False))
        z,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1])
        return z,valid,self.byte_init(z[torch.arange(len(x)),length-1]).tanh().unsqueeze(0)
    def byte_decode(self,x,z,valid,initial,y):
        h,_=self.byte_decoder(self.byte_embed(y),initial)
        logatt=(self.byte_q(h)@self.byte_k(z).transpose(1,2)/96**.5).masked_fill(~(valid&(x<256))[:,None,:],-torch.inf).log_softmax(-1)
        a=logatt.exp();features=torch.cat([h,a@z],-1)
        lm=self.byte_out(features).log_softmax(-1);g=self.byte_gate(features)
        cp=torch.zeros_like(lm).scatter_add(2,x[:,None,:].expand(-1,y.shape[1],-1),a)
        return torch.logaddexp(lm+F.logsigmoid(-g),cp.clamp_min(1e-30).log()+F.logsigmoid(g)),logatt,g.squeeze(-1)
def freeze(m):
    for k,v in m.named_parameters():v.requires_grad_(k.startswith('byte_'))
def encode(row):
    a=list(row['prompt'].encode());b=list(row['answer'].encode())
    if not a or not b or len(a)+2>N or len(b)+1>M:return None
    x=[BOS]+a+[EOS];y=[BOS]+b;target=b+[EOS]
    starts=[i for i in range(len(x)-len(b)+1) if x[i:i+len(b)]==b]
    labels=[-1]*M
    if len(starts)==1:
        for j in range(len(b)):labels[j]=starts[0]+j
    return x+[PAD]*(N-len(x)),y+[PAD]*(M-len(y)),target+[PAD]*(M-len(target)),labels
def train(m,o,rows,r,steps):
    m.train();losses=[];targets=align=0
    for i in range(steps):
        rr=[r.choice(rows[0]) for _ in range(8)]+[r.choice(rows[1]) for _ in range(8)]
        x,y,target,label=[torch.tensor(v) for v in zip(*rr)]
        o.zero_grad(set_to_none=True);z,v,init=m.byte_encode(x);log,att,g=m.byte_decode(x,z,v,init,y)
        loss=F.nll_loss(log.reshape(-1,259),target.reshape(-1),ignore_index=PAD);mask=label>=0
        if mask.any():loss=loss+.35*(-att[mask].gather(1,label[mask].unsqueeze(1)).mean())+.1*F.softplus(-g[mask]).mean()
        terminal=target==EOS
        if terminal.any():loss=loss+.1*F.softplus(g[terminal]).mean()
        assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        targets+=int((target!=PAD).sum());align+=int(mask.sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('BYTE_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'example_exposures':steps*16,'byte_targets':targets,'aligned_byte_targets':align,'last400_loss':sum(losses[-400:])/min(400,len(losses))}
@torch.no_grad()
def generate(m,row):
    m.eval();a=list(row['prompt'].encode())
    if not a or len(a)+2>N:return '',False,True
    x=torch.tensor([[BOS]+a+[EOS]]);z,v,init=m.byte_encode(x);y=[BOS];out=[];stop=False
    for _ in range(M):
        log,_,_=m.byte_decode(x,z,v,init,torch.tensor([y]));log=log[0,-1].clone();log[[PAD,BOS]]=-torch.inf;k=int(log.argmax())
        if k==EOS:stop=True;break
        out.append(k);y.append(k)
    return bytes(out).decode('utf-8',errors='replace'),stop,False
def assess(m,rows):
    out=[]
    for row in rows:
        pred,eos,overflow=generate(m,row);out.append({**row,'prediction':pred,'exact':pred==row['answer'],'eos':eos,'overflow':overflow})
    return {'total':len(out),'exact':sum(v['exact'] for v in out),'eos':sum(v['eos'] for v in out),'overflow':sum(v['overflow'] for v in out),'cases':out}
def diverse(n,seed,held):
    rng=random.Random(seed);out=[];seen=set()
    # Train on varied delimiters and lengths; hold out new verbal forms
    # and a disjoint initial-character alphabet.
    initial='jqvxz' if held else 'bcdfghlmnprstw'
    def word():
        return rng.choice(initial)+''.join(rng.choice('aeiou')+rng.choice('bcdfghjklmnprstvwxz') for _ in range(rng.randint(1,6)))
    while len(out)<n:
        a,b,c=word(),word(),word()
        if len({a,b,c})!=3:continue
        k=len(out)%4;j=rng.randrange(3);vals=[a,b,c]
        left,right=rng.choice([('(',')'),('[',']'),('<','>'),('"','"'),('{','}')])
        if k==0:
            q=f'Write only the characters enclosed by {left}{a}{right}.' if held else rng.choice([f'Copy {left}{a}{right} without punctuation.',f'Return the identifier {left}{a}{right} exactly.',f'Identifier {left}{a}{right}. Give its contents.',f'Extract the text inside {left}{a}{right}.']);ans=a
        elif k==1:
            q=f'From the list {left}{a}; {b}; {c}{right}, supply entry {j+1}.' if held else f'Return item {j+1} from {left}{a}, {b}, {c}{right}.';ans=vals[j]
        elif k==2:
            q=f'Three assignments: L={a}, M={b}, N={c}. Resolve {["L","M","N"][j]}.' if held else f'Lookup A={a}; B={b}; C={c}. Return {["A","B","C"][j]}.';ans=vals[j]
        else:
            q=f'Which identifier is between {a} and {c} in {left}{a}, {b}, {c}{right}?' if held else f'Copy the middle entry in {left}{a} {b} {c}{right}.';ans=b
        q+='\nAnswer:'
        if q in seen:continue
        seen.add(q);out.append({'prompt':q,'answer':ans,'kind':'delimiter_diverse','task':k})
    return out
def direct(n,seed,held):
    rng=random.Random(seed);out=[];seen=set()
    alphabet='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-'
    while len(out)<n:
        def word():
            return ''.join(rng.choice(alphabet) for _ in range(rng.randint(3,18)))
        a,b,c=word(),word(),word()
        if len({a,b,c})!=3 or any(x in y for x in (a,b,c) for y in (a,b,c) if x!=y):continue
        k=len(out)%4;j=rng.randrange(3);vals=[a,b,c]
        left,right=rng.choice([('[',']'),('(',')'),('<','>'),('{','}'),('"','"')])
        lead=rng.choice(['','Record: ','Data entry. ','Please check the following. '])
        if k==0:
            ans=a
            q=f'Transcribe precisely what is between {left} and {right}: {left}{a}{right}.' if held else rng.choice([f'Copy {left}{a}{right} exactly.',f'Output only the contents of {left}{a}{right}.',f'Identifier: {left}{a}{right}. Return its value.'])
        elif k==1:
            ans=vals[j]
            q=f'Choose element number {j+1} from {a} / {b} / {c}.' if held else f'List {left}{a}; {b}; {c}{right}. Copy entry {j+1}.'
        elif k==2:
            ans=vals[j]
            q=f'For label {["red","blue","green"][j]}, transcribe its assigned value. red={a}, blue={b}, green={c}.' if held else f'A={a}; B={b}; C={c}. Copy the value of {["A","B","C"][j]}.'
        else:
            ans=b
            q=f'Between {a} and {c}, which string occurs in the sequence {a} {b} {c}?' if held else f'Return the middle token from {a} {b} {c}.'
        q=lead+q+'\nAnswer:'
        row={'prompt':q,'answer':ans,'kind':'direct27','task':k}
        if q in seen or encode(row) is None:continue
        seen.add(q);out.append(row)
    return out

def main():
    a=argparse.ArgumentParser()
    for n in ('parent','factual','out'):a.add_argument(n,type=pathlib.Path)
    a=a.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(240071);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=ByteResponse
    for root in (a.parent,a.factual):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'byte-step156640.pt');assert start==156640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'byte-fp32.safetensors')));rc.verify_quant(old,a.parent/'byte-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prior=json.loads((a.parent/'benchmark.json').read_text());tests={k:v['cases'] for k,v in prior['tests'].items()}
    tests['new_delimiters']=diverse(512,250074,True)
    tests['fresh_direct27']=direct(512,270074,True)
    blocked={t.norm(v['prompt']) for rr in tests.values() for v in rr};answers={v['answer'] for rr in tests.values() for v in rr}
    rows=[];training=[];seen=set()
    # Include varied existing identifier instructions and new disjoint samples.
    pool=t.read_jsonl(a.parent/'training.jsonl')+direct(40000,270073,False)
    for v in pool:
        k=t.norm(v['prompt'])
        if k in seen or k in blocked or v['answer'] in answers:continue
        z=encode(v)
        if z is None:continue
        seen.add(k);training.append(v);rows.append(z)
    assert len(rows)>=24000 and sum(any(i>=0 for i in z[3]) for z in rows)>=12000
    m,o=old,oo;dest=dict(m.named_parameters());frozen={k:v.detach().clone() for k,v in dest.items() if not k.startswith('byte_')};moments={k:copy.deepcopy(o.state[dest[k]]) for k in frozen}
    freeze(m);tc.Model=ByteResponse;fset,meta=fresh(a.out.parent/'fresh',tok);base=tc.evaluate(old,*fset);assert tc.evaluate(m,*fset)==base
    facts=json.loads((a.factual/'benchmark.json').read_text())['tests']['fresh_fact_pairs']['cases']
    factbase=p.assess(old,tok,facts);assert factbase['exact']==148 and p.assess(m,tok,facts)==factbase
    baseline={k:assess(m,v) for k,v in tests.items()}
    extra=[z for v,z in zip(training,rows) if v['kind']=='direct27'];assert len(extra)>=38000
    replay=[z for v,z in zip(training,rows) if v['kind']!='direct27'];assert len(replay)>=50000
    rows=(replay,extra)
    stages=[]
    for i,lr in enumerate((.0002,.0001,.00005),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,rows,r,2000);step=start+2000*i;cp=a.out/f'byte-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for k,v in frozen.items():assert torch.equal(v,dest[k]) and tc.state_equal(moments[k],o.state[dest[k]])
    assert tc.evaluate(m,*fset)==base and p.assess(m,tok,facts)==factbase
    results={k:assess(m,v) for k,v in tests.items()}
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    train(x,xo,rows,xr,8);train(y,yo,rows,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,rows,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'byte-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'byte-int8.safetensors');rc.verify_quant(m,a.out/'byte-int8.safetensors')
    report={'scope':'specialized byte autoregressive interface; factual response and causal paths separately frozen; no automatic routing or general reasoning claim','parent_step':start,'selected_step':step,'updates':6000,'training_examples':len(training),'new_examples':len(extra),'baseline_tests':baseline,'stages':stages,'fresh_holdout':meta,'fresh_fp32':base,'preserved_fact_exact':factbase['exact'],'tests':results,'int8_tests':{k:assess(qm,v) for k,v in tests.items()},'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in training))
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':96,'byte_vocab':259,'byte_context':N,'byte_response':M,'interface':'explicit byte generation'},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F27_BYTE_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','baseline_tests','tests','int8_tests')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
