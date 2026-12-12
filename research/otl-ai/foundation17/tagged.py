"""Instruction-specific causal adapter with an explicit task boundary.
Frozen WideFF parent; ordinary narrative forward remains unchanged if SEP absent.
No answer extraction rules at inference. Synthetic nonce tasks are separately labeled.
"""
import argparse,copy,hashlib,json,pathlib,random,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation16'));sys.path.insert(0,str(ROOT/'foundation15'))
import depth,wideff,instruction
from corpus17 import load
from fresh17 import fresh
from independent_eval import norm
from copy_ablation import source_cases,read_jsonl
rc=depth.rc;tc=rc.tc;Wide=wideff.WideFF
class Tagged(Wide):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.task_adapter=nn.ModuleList([nn.Sequential(nn.Linear(96,128),nn.GELU(),nn.Linear(128,96)) for _ in self.blocks])
        self.task_sep=nn.Parameter(torch.zeros(96))
        self.task_q=nn.Linear(96,48,bias=False);self.task_k=nn.Linear(96,48,bias=False);self.task_gate=nn.Linear(96,1)
        for ad in self.task_adapter:
            ad.apply(self.init);nn.init.zeros_(ad[-1].weight);nn.init.zeros_(ad[-1].bias)
        self.task_q.apply(self.init);self.task_k.apply(self.init)
        nn.init.zeros_(self.task_gate.weight);nn.init.constant_(self.task_gate.bias,-4.)
    def forward(self,x):
        if not bool((x==tc.SEP).any()):return super().forward(x)
        marker=x==tc.SEP;active=marker.cumsum(1)>0
        emb=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))+marker.unsqueeze(-1)*self.task_sep
        h=emb
        for b,ad in zip(self.blocks,self.task_adapter):
            h=b(h);h=h+ad(h)*active.unsqueeze(-1)
        h=self.norm(h)
        logits=F.linear(h,self.embed.weight)
        lm=logits.log_softmax(-1)
        scores=self.task_q(h)@self.task_k(emb).transpose(-1,-2)/(48**.5)
        pos=torch.arange(x.shape[1],device=x.device)
        causal=pos[None,:]<=pos[:,None]
        # Copy only prior prompt tokens (not the generated answer).
        prompt=(~active)&(x!=tc.PAD)
        allowed=causal[None,:,:]&prompt[:,None,:]
        # BOS fallback prevents empty rows when there is no preceding prompt.
        allowed[:,:,0]=True
        scores=scores.masked_fill(~allowed,-torch.inf)
        att=scores.softmax(-1);cp=torch.zeros_like(lm).scatter_add(2,x[:,None,:].expand(-1,x.shape[1],-1),att)
        gate=self.task_gate(h)
        mixed=torch.logaddexp(lm+F.logsigmoid(-gate),cp.clamp_min(1e-30).log()+F.logsigmoid(gate))
        return torch.where(active.unsqueeze(-1),mixed,logits)
def freeze(m):
    for n,p in m.named_parameters():p.requires_grad_(n.startswith('task_'))
def migrate(old,oo):
    m=Tagged(old.vocab);o=tc.optimizer(m)
    dest=dict(m.named_parameters())
    with torch.no_grad():
        for n,p in old.named_parameters():
            q=dest[n];q.copy_(p);o.state[q]=copy.deepcopy(oo.state[p]);assert torch.equal(q,p) and tc.state_equal(o.state[q],oo.state[p])
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        freeze(m);old.eval();m.eval();g=torch.Generator().manual_seed(170055)
        x=torch.randint(0,1028,(4,96),generator=g);x[x==tc.SEP]=0
        assert torch.equal(old(x),m(x))
        x[:,48]=tc.SEP;z=m(x);y=x.clone();y[:,80:]=0
        assert torch.allclose(z[:,:80],m(y)[:,:80],atol=3e-5,rtol=0)
        assert torch.allclose(z[:,48:].exp().sum(-1),torch.ones_like(z[:,48:,0]),atol=1e-5)
    return m,o,{'parent_parameters':sum(p.numel() for p in old.parameters()),'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'untagged_logits_exact':True,'causal_mask_passed':True}
def nonce_cases(n,seed,held=False):
    rng=random.Random(seed);out=[];seen=set()
    # Generate unfamiliar, compositional strings rather than a fixed list of answers.
    # Train/test use disjoint starting letter sets, and different question wording.
    starts='jkvxz' if held else 'bcdfghlmnprstw'
    def word():
        return rng.choice(starts)+''.join(rng.choice('aeiou')+rng.choice('bcdfghjklmnprstvwxz') for _ in range(rng.choice((2,3))))
    while len(out)<n:
        a,b,c=word(),word(),word()
        if len({a,b,c})!=3:continue
        k=len(out)%4
        if k==0:
            q=f'Reproduce the identifier <{a}>.' if held else rng.choice([f'Copy this label exactly: {a}.',f'The code is {a}. Return only the code.',f'Write the identifier {a}.']);answer=a
        elif k==1:
            j=rng.randrange(3);answer=(a,b,c)[j]
            q=f'Return entry {j+1} from [{a}, {b}, {c}].' if held else rng.choice([f'Choose the {"first second third".split()[j]} term: {a} {b} {c}.',f'List: {a}, {b}, {c}. Give item {j+1}.'])
        elif k==2:
            j=rng.randrange(3);answer=(a,b,c)[j];key=('X','Y','Z')[j]
            q=f'Table X={a}; Y={b}; Z={c}. Resolve {key}.' if held else rng.choice([f'X means {a}. Y means {b}. Z means {c}. What is {key}?',f'Values: X:{a}, Y:{b}, Z:{c}. Give the value of {key}.'])
        else:
            answer=b;q=f'Which label is directly between {a} and {c} in "{a} {b} {c}"?' if held else rng.choice([f'From {a} {b} {c}, return the word after {a}.',f'What comes before {c} in {a} {b} {c}?'])
        prompt=q+'\nAnswer:'
        if prompt in seen:continue
        seen.add(prompt);out.append({'kind':('copy','position','mapping','neighbor')[k],'prompt':prompt,'answer':answer,'source':'original nonce diagnostic'})
    return out
def encoded(tok,rows):
    result=[]
    for r in rows:
        p=[tc.BOS]+tok.encode(r['prompt'])+[tc.SEP]
        a=tok.encode(' '+r['answer'].strip())+[tc.EOS]
        if len(p)+len(a)>97:continue
        ids=p+a;x=ids[:-1];y=ids[1:];y[:len(p)-1]=[tc.PAD]*(len(p)-1)
        x=x+[tc.PAD]*(96-len(x));y=y+[tc.PAD]*(96-len(y))
        result.append((x,y))
    return result
@torch.no_grad()
def answer(m,tok,prompt):
    m.eval();p=[tc.BOS]+tok.encode(prompt)+[tc.SEP];new=[]
    if len(p)>78:return '',False
    stop=False
    for _ in range(18):
        z=m(torch.tensor([p+new]))[0,-1].clone();z[[tc.PAD,tc.BOS,tc.SEP]]=-torch.inf
        j=int(z.argmax())
        if j==tc.EOS:stop=True;break
        new.append(j)
        if '\n' in tok.decode(new).strip():break
    return tok.decode(new).strip(),stop
def assess(m,tok,rows,tagged):
    from independent_eval import free_answer
    result=[];metrics={}
    for r in rows:
        pred,stop=answer(m,tok,r['prompt']) if tagged else (free_answer(m,tok,r['prompt'],96),False)
        exact=norm(pred)==norm(r['answer']);strict=pred==r['answer'].strip()
        d=metrics.setdefault(r['kind'],{'n':0,'exact':0,'strict':0});d['n']+=1;d['exact']+=exact;d['strict']+=strict
        result.append({**r,'generated':pred,'exact':exact,'strict':strict,'eos':stop})
    return {'total':len(rows),'exact':sum(x['exact'] for x in result),'strict':sum(x['strict'] for x in result),'metrics':metrics,'cases':result}
def train(m,o,rows,rng,steps):
    m.train();losses=[];targets=0
    for i in range(steps):
        r=[rng.choice(rows) for _ in range(8)];x=torch.tensor([x for x,y in r]);y=torch.tensor([y for x,y in r])
        o.zero_grad(set_to_none=True);z=m(x);loss=F.cross_entropy(z.reshape(-1,1028),y.reshape(-1),ignore_index=tc.PAD)
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step();targets+=int((y!=tc.PAD).sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('TAG_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'response_targets':targets,'first400':sum(losses[:400])/min(400,len(losses)),'last400':sum(losses[-400:])/min(400,len(losses))}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger','tail','instructions'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(170055);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=Wide
    for root in (a.parent,a.instructions):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'wideff-step96640.pt');assert start==96640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'wideff-fp32.safetensors')));rc.verify_quant(old,a.parent/'wideff-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail)
    prior=read_jsonl(a.instructions/'instruction-train.jsonl');assert len(prior)==44000
    tailqa=source_cases(docs[-100000:],tok,8000);del docs
    nonce=nonce_cases(16000,170061);nonce_test=nonce_cases(128,170062,True)
    assert not {c['answer'] for c in nonce}&{c['answer'] for c in nonce_test}
    tests={'source_heldout':read_jsonl(a.instructions/'source-heldout.jsonl'),'nonce':nonce_test}
    for phase in (14,16,17):
        path=ROOT/f'foundation{phase}'/('independent-cases.json' if phase==14 else 'authored-cases.json')
        tests[f'authored{phase}']=json.loads(path.read_text())['cases']
    forbidden={norm(x['prompt']) for rr in tests.values() for x in rr};training=[];seen=set()
    for row in prior+tailqa+nonce:
        key=norm(row['prompt'])
        if key in seen or key in forbidden:continue
        if not encoded(tok,[row]):continue
        training.append(row);seen.add(key)
    assert len(training)>=65000 and not seen&forbidden
    rows=encoded(tok,training);assert len(rows)==len(training)
    fset,meta=fresh(a.out.parent/'fresh',tok);baseline=tc.evaluate(old,*fset)
    basetests={k:assess(old,tok,v,False) for k,v in tests.items()}
    m,o,migration=migrate(old,oo);tc.Model=Tagged
    stages=[]
    for i,lr in enumerate((.001,.0005,.00025),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,rows,r,2000);step=start+2000*i
        cp=a.out/f'tagged-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append({'step':step,'checkpoint':cp.name,'training':tr})
        print('TAG_STAGE',json.dumps(stages[-1]),flush=True)
    best=a.out/stages[-1]['checkpoint'];m,o,r,step=tc.load_checkpoint(best);freeze(m)
    oldp=dict(old.named_parameters())
    for n,p in m.named_parameters():
        if n in oldp:assert torch.equal(p,oldp[n]) and tc.state_equal(o.state[p],oo.state[oldp[n]])
    final=tc.evaluate(m,*fset);assert abs(final['nll']-baseline['nll'])<.01
    finaltests={k:assess(m,tok,v,True) for k,v in tests.items()}
    x,xo,xr,_=tc.load_checkpoint(best);y,yo,yr,_=tc.load_checkpoint(best);freeze(x);freeze(y)
    train(x,xo,rows,xr,8);train(y,yo,rows,yr,4);temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);freeze(y);train(y,yo,rows,yr,4);temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'tagged-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'tagged-int8.safetensors');rc.verify_quant(m,a.out/'tagged-int8.safetensors');qfresh=tc.evaluate(qm,*fset);qtests={k:assess(qm,tok,v,True) for k,v in tests.items()}
    (a.out/'instruction-train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in training))
    (a.out/'nonce-heldout.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in nonce_test))
    report={'parent_step':start,'selected_step':step,'selected_checkpoint':best.name,'updates':6000,'migration':migration,'training_examples':len(training),'source_tail_examples_generated':len(tailqa),'nonce_train_examples_generated':len(nonce),'corpus':manifest,'stages':stages,'fresh_holdout':meta,'baseline_fresh':baseline,'final_fresh':final,'int8_fresh':qfresh,'baseline_tests':basetests,'final_tests':finaltests,'int8_tests':qtests,'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'scope':'explicit SEP-framed instruction interface, not ordinary untagged prompt equivalence','promotion':'blocked','historical_admission':0}
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':96,'layers':8,'width':96,'ff':768,'heads':4,'instruction_separator_id':tc.SEP,'instruction_adapter':True,'neural_copy':True},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'ATTRIBUTION.txt').write_text('TinyStories CDLA-Sharing-1.0 evidence questions plus original instruction and nonce tasks. Tail-derived source_index is relative to the last 100000 ordered corpus rows; prior 44000 examples retain their original provenance. See upstream manifests.\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('TAG_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','fresh_holdout','baseline_tests','final_tests','int8_tests')}|{k:{n:{'exact':v['exact'],'strict':v['strict'],'total':v['total'],'metrics':v['metrics']} for n,v in report[k].items()} for k in ('baseline_tests','final_tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
