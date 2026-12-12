"""Separate autoregressive neural response decoder over frozen span encoder.
No answer-span selection at inference; free sequence generation with EOS.
Keep underlying causal LM and span interface exactly intact."""
import argparse,copy,json,pathlib,random,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation19'));sys.path.insert(0,str(ROOT/'foundation17'))
import span as p
import counterfactual as cf
sys.path.insert(0,str(ROOT/'foundation21'))
from fresh22 import fresh
rc=p.rc;tc=p.tc;t=p.t
MAX=24
class Response(p.Span):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.response_init=nn.Linear(192,192)
        self.response_rnn=nn.GRU(96,192,batch_first=True)
        self.response_q=nn.Linear(192,128,bias=False);self.response_k=nn.Linear(192,128,bias=False)
        self.response_out=nn.Sequential(nn.Linear(384,192),nn.GELU(),nn.Linear(192,vocab))
        self.response_gate=nn.Linear(384,1)
    def encode_prompt(self,x):
        valid=x!=tc.PAD;idx=valid.sum(1)-1
        with torch.no_grad():
            emb=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))
            h=self.norm(self.blocks(emb))
            pack=nn.utils.rnn.pack_padded_sequence(torch.cat([emb,h],-1),valid.sum(1).cpu(),batch_first=True,enforce_sorted=False)
            z,_=self.span_rnn(pack);z,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1])
        return z,valid,self.response_init(z[torch.arange(len(x)),idx]).tanh().unsqueeze(0)
    def decode(self,x,z,valid,initial,y):
        h,_=self.response_rnn(self.embed(y).detach(),initial)
        scores=self.response_q(h)@self.response_k(z).transpose(1,2)/128**.5
        allowed=valid&(x!=tc.BOS)&(x!=tc.SEP)
        att=scores.masked_fill(~allowed[:,None,:],-torch.inf).softmax(-1)
        features=torch.cat([h,att@z],-1)
        lm=self.response_out(features).log_softmax(-1)
        cp=torch.zeros_like(lm).scatter_add(2,x[:,None,:].expand(-1,y.shape[1],-1),att)
        g=self.response_gate(features)
        return torch.logaddexp(lm+F.logsigmoid(-g),cp.clamp_min(1e-30).log()+F.logsigmoid(g))
    def response(self,x,y):
        z,v,i=self.encode_prompt(x);return self.decode(x,z,v,i,y)
def freeze(m):
    for n,v in m.named_parameters():v.requires_grad_(n.startswith('response_'))
def prompt(tok,s):
    x=[tc.BOS]+tok.encode(s)+[tc.SEP]
    if len(x)>96:return None
    return x+[tc.PAD]*(96-len(x))
def encode(tok,row):
    x=prompt(tok,row['prompt']);y=tok.encode(row['answer'].strip())+[tc.EOS]
    if x is None or len(y)>MAX or len(y)<2:return None
    a=[tc.BOS]+y[:-1];return x,a+[tc.PAD]*(MAX-len(a)),y+[tc.PAD]*(MAX-len(y))
def arithmetic(n,seed,held):
    rng=random.Random(seed);out=[];seen=set()
    attempt=0
    while len(out)<n and attempt<20000:
        a,b=rng.randrange(1,20),rng.randrange(1,20);k=attempt%3;attempt+=1
        if k==0:
            q=f'Compute {a} plus {b}. Give the number.' if held else rng.choice([f'Add {a} and {b}.',f'What is {a} + {b}?']);ans=a+b
        elif k==1:
            a,b=max(a,b),min(a,b);q=f'Find the difference between {a} and {b}.' if held else rng.choice([f'Subtract {b} from {a}.',f'What is {a} - {b}?']);ans=a-b
        else:
            q=f'Give the integer immediately after {a}.' if held else rng.choice([f'What number comes after {a}?',f'Increment {a} by one.']);ans=a+1
        q+='\nAnswer:'
        if q in seen:continue
        seen.add(q);out.append({'prompt':q,'answer':str(ans),'kind':'arithmetic'})
        # bounded unique question population (two operations + successor)
        if len(out)>1000:break
    assert len(out)==n
    return out
def train(m,o,rows,rng,steps):
    m.train();losses=[];tokens=0
    for i in range(steps):
        rr=[rng.choice(rows) for _ in range(16)]
        x=torch.tensor([v[0] for v in rr]);y=torch.tensor([v[1] for v in rr]);target=torch.tensor([v[2] for v in rr])
        o.zero_grad(set_to_none=True);z=m.response(x,y)
        loss=F.nll_loss(z.reshape(-1,1028),target.reshape(-1),ignore_index=tc.PAD)
        assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step();losses.append(float(loss.detach()));tokens+=int((target!=tc.PAD).sum())
        if (i+1)%400==0:print('RESPONSE_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'example_exposures':steps*16,'response_targets':tokens,'last400_loss':sum(losses[-400:])/min(400,len(losses))}
@torch.no_grad()
def generate(m,tok,s):
    m.eval();ids=prompt(tok,s)
    if ids is None:return '',False
    x=torch.tensor([ids]);z,v,i=m.encode_prompt(x);y=[tc.BOS];out=[];stop=False
    for _ in range(MAX):
        log=m.decode(x,z,v,i,torch.tensor([y]))[0,-1].clone();log[[tc.PAD,tc.BOS,tc.SEP]]=-torch.inf
        k=int(log.argmax())
        if k==tc.EOS:stop=True;break
        out.append(k);y.append(k)
    return tok.decode(out).strip(),stop
def assess(m,tok,rows):
    result=[]
    for row in rows:
        pred,eos=generate(m,tok,row['prompt']);result.append({**row,'prediction':pred,'exact':pred==row['answer'].strip(),'normalized_exact':t.norm(pred)==t.norm(row['answer']),'eos':eos})
    return {'total':len(result),'exact':sum(r['exact'] for r in result),'normalized_exact':sum(r['normalized_exact'] for r in result),'eos':sum(r['eos'] for r in result),'cases':result}
def novel_facts():
    rng=random.Random(220074);out=[];seen=set()
    names=['Nell','Hugo','Vera','Cleo','Otis','Theo','Ada','Jade']
    items=['comb','flute','bead','fork','lamp','glove','sock','map']
    places=['dock','cave','beach','farm','gate','bridge']
    while len(out)<256:
        a,b=rng.sample(names,2);u,v=rng.sample(items,2);l,m=rng.sample(places,2)
        k=(len(out)//2)%2
        if k==0:
            render=lambda x,y:f'{a} collected the {x}. Later {b} collected the {y}. Name the thing collected by {a}.\nAnswer:'
            x,y=u,v
        else:
            render=lambda x,y:f'The {u} stayed near the {x}. The {v} stayed near the {y}. Give the location of the {u}.\nAnswer:'
            x,y=l,m
        p,q=render(x,y),render(y,x)
        if p in seen or q in seen:continue
        seen.update((p,q));out.extend([{'prompt':p,'answer':x,'kind':'novel_fact'},{'prompt':q,'answer':y,'kind':'novel_fact'}])
    return out
def main():
    a=argparse.ArgumentParser()
    for n in ('parent','out','source','contrast','spanparent'):a.add_argument(n,type=pathlib.Path)
    a=a.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(210071);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=Response
    for root in (a.parent,a.source,a.contrast,a.spanparent):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'response-step144640.pt');assert start==144640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'response-fp32.safetensors')));rc.verify_quant(old,a.parent/'response-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prior=t.read_jsonl(a.parent/'training.jsonl');source=t.read_jsonl(a.source/'source-heldout.jsonl')
    tests={'source':source,'nonce':t.read_jsonl(a.spanparent/'fresh-nonce.jsonl'),'arithmetic':arithmetic(96,210074,True),'counterfactual':[{'prompt':r[k],'answer':r['answer_'+k],'kind':r['kind']} for r in cf.cases() for k in ('a','b')]}
    for phase in (14,16,17):
        path=ROOT/f'foundation{phase}'/('independent-cases.json' if phase==14 else 'authored-cases.json')
        tests[f'authored{phase}']=json.loads(path.read_text())['cases']
    tests['fresh_fact_pairs']=novel_facts()
    blocked={t.norm(v['prompt']) for rr in tests.values() for v in rr}
    rows=[];training=[];seen=set()
    paired=t.read_jsonl(a.contrast/'paired-train.jsonl')
    for v in prior+paired:
        k=t.norm(v['prompt'])
        if k in blocked or k in seen:continue
        z=encode(tok,v)
        if not z:continue
        seen.add(k);training.append(v);rows.append(z)
    assert len(rows)>95000 and not seen&blocked
    # Arithmetic probes are template-held-out, not held-out arithmetic operands.
    # Oversample separately to prevent the small non-extractive pool disappearing.
    ar=[z for v,z in zip(training,rows) if v['kind']=='arithmetic'];assert len(ar)>=200
    m,o=old,oo;dst=dict(m.named_parameters())
    frozen={n:v.detach().clone() for n,v in m.named_parameters() if not n.startswith('response_')}
    moments={n:copy.deepcopy(o.state[dst[n]]) for n in frozen}
    freeze(m);tc.Model=Response
    fset,meta=fresh(a.out.parent/'fresh',tok);base=tc.evaluate(old,*fset);assert tc.evaluate(m,*fset)==base
    basespans=p.assess(old,tok,source);stages=[]
    cfpool=[z for v,z in zip(training,rows) if v['kind']=='paired_fact'];assert len(cfpool)>=15000
    pool=rows+ar*16+cfpool*3
    baseline={k:assess(m,tok,v) for k,v in tests.items()}
    for i,lr in enumerate((.0004,.0002,.0001),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,pool,r,2000);step=start+2000*i;cp=a.out/f'response-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for n,v in frozen.items():assert torch.equal(v,dst[n]) and tc.state_equal(moments[n],o.state[dst[n]])
    assert tc.evaluate(m,*fset)==base and p.assess(m,tok,source)==basespans
    results={k:assess(m,tok,v) for k,v in tests.items()}
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    train(x,xo,pool,xr,8);train(y,yo,pool,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,pool,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'response-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'response-int8.safetensors');rc.verify_quant(m,a.out/'response-int8.safetensors')
    report={'scope':'continued dedicated decoder; prior diagnostics reused and fresh templated fact pairs reported separately; not general reasoning','parent_step':start,'selected_step':step,'updates':6000,'training_examples':len(rows),'arithmetic_examples':len(ar),'stages':stages,'fresh_holdout':meta,'fresh_fp32':base,'unchanged_span_exact':basespans['exact'],'baseline_tests':baseline,'paired_examples':len(cfpool),'tests':results,'int8_tests':{k:assess(qm,tok,v) for k,v in tests.items()},'frozen_span_lm_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in training))
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':96,'layers':8,'width':96,'ff':768,'decoder':'GRU attention and neural copy','max_response_tokens':MAX},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F22_RESPONSE_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','baseline_tests','tests','int8_tests')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
