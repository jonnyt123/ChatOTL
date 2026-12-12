"""Token-aligned neural response continuation with disjoint copy diagnostics.
No span/answer selection during inference. Auxiliary position supervision is
only available in training, from exact contiguous token matches in the prompt.
"""
import argparse,copy,json,pathlib,random,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation22'))
import response_continue as p
from fresh23 import fresh
tc=p.tc;rc=p.rc;t=p.t
class Response(p.Response):
    def train_logits(self,x,y):
        z,valid,initial=self.encode_prompt(x)
        h,_=self.response_rnn(self.embed(y).detach(),initial)
        scores=self.response_q(h)@self.response_k(z).transpose(1,2)/128**.5
        allowed=valid&(x!=tc.BOS)&(x!=tc.SEP)
        logatt=scores.masked_fill(~allowed[:,None,:],-torch.inf).log_softmax(-1)
        att=logatt.exp();features=torch.cat([h,att@z],-1)
        lm=self.response_out(features).log_softmax(-1)
        cp=torch.zeros_like(lm).scatter_add(2,x[:,None,:].expand(-1,y.shape[1],-1),att)
        g=self.response_gate(features)
        logits=torch.logaddexp(lm+F.logsigmoid(-g),cp.clamp_min(1e-30).log()+F.logsigmoid(g))
        return logits,logatt,g.squeeze(-1)
def novel(n,seed,held):
    rng=random.Random(seed);out=[];seen=set()
    alphabet='jqvxz' if held else 'bcdfghlmnprstw'
    def word():
        return rng.choice(alphabet)+''.join(rng.choice('aeiou')+rng.choice('bcdfghjklmnprstvwxz') for _ in range(rng.choice((2,3,4))))
    while len(out)<n:
        a,b,c=word(),word(),word()
        if len({a,b,c})!=3:continue
        k=len(out)%4;j=rng.randrange(3);vals=[a,b,c]
        if k==0:
            q=f'Output the exact string ({a}).' if held else rng.choice([f'Identifier: [{a}]. Copy the identifier.',f'Repeat {a} without changes.']);ans=a
        elif k==1:
            q=f'Extract value number {j+1} from ({a}; {b}; {c}).' if held else rng.choice([f'Entries: {a}, {b}, {c}. Return number {j+1}.',f'Give the {["first","second","third"][j]} identifier in [{a} {b} {c}].']);ans=vals[j]
        elif k==2:
            q=f'A:{a}; B:{b}; C:{c}. Which string is assigned to {["A","B","C"][j]}?' if held else f'Keys: A={a}, B={b}, C={c}. Copy the value for {["A","B","C"][j]}.';ans=vals[j]
        else:
            q=f'In the sequence ({a}, {b}, {c}), extract the middle string.' if held else f'Three identifiers are {a} {b} {c}. Return the one between the others.';ans=b
        q+='\nAnswer:'
        if q in seen:continue
        seen.add(q);out.append({'prompt':q,'answer':ans,'kind':'new_nonce','task':k})
    return out
def encode(tok,r):
    row=p.encode(tok,r)
    if row is None:return None
    x,y,target=row
    ans=target[:target.index(tc.EOS)]
    # Exact full answer token span only, no approximate or partial labels.
    starts=[i for i in range(len(x)-len(ans)+1) if x[i:i+len(ans)]==ans]
    label=[-1]*p.MAX
    if len(starts)==1:
        for j in range(len(ans)):label[j]=starts[0]+j
    return x,y,target,label
def train(m,o,pools,rng,steps):
    m.train();losses=[];tokens=aligned=0
    for i in range(steps):
        rr=[rng.choice(pools[k]) for k,n in (('prior',8),('facts',4),('nonce',4)) for _ in range(n)]
        x,y,target,label=[torch.tensor(v) for v in zip(*rr)]
        o.zero_grad(set_to_none=True);log,att,g=m.train_logits(x,y)
        loss=F.nll_loss(log.reshape(-1,1028),target.reshape(-1),ignore_index=tc.PAD)
        mask=label>=0
        if mask.any():
            loss=loss+.20*(-att[mask].gather(1,label[mask].unsqueeze(1)).mean())+.05*F.softplus(-g[mask]).mean()
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        tokens+=int((target!=tc.PAD).sum());aligned+=int(mask.sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F23_RESPONSE_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'example_exposures':steps*16,'response_targets':tokens,'aligned_target_exposures':aligned,'last400_loss':sum(losses[-400:])/min(400,len(losses))}
def main():
    a=argparse.ArgumentParser()
    for n in ('parent','out','source','spanparent'):a.add_argument(n,type=pathlib.Path)
    a=a.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(230071);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=Response
    for root in (a.parent,a.source,a.spanparent):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'response-step150640.pt');assert start==150640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'response-fp32.safetensors')));rc.verify_quant(m,a.parent/'response-int8.safetensors');p.freeze(m)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prev=json.loads((a.parent/'benchmark.json').read_text())
    tests={k:[{n:v for n,v in row.items() if n not in ('prediction','exact','normalized_exact','eos')} for row in d['cases']] for k,d in prev['tests'].items()}
    tests['novel_nonce']=novel(512,230074,True)
    blocked={t.norm(v['prompt']) for rr in tests.values() for v in rr};blocked_answers={v['answer'] for v in tests['novel_nonce']+tests['nonce']}
    prior=t.read_jsonl(a.parent/'training.jsonl');new=novel(16000,230073,False)
    seen=set();rows=[];pools={'prior':[],'facts':[],'nonce':[]}
    for v in prior+new:
        key=t.norm(v['prompt'])
        if key in blocked or key in seen or v['answer'] in blocked_answers:continue
        z=encode(tok,v)
        if z is None:continue
        seen.add(key);rows.append(v);pools['nonce' if v['kind']=='new_nonce' else 'facts' if v['kind']=='paired_fact' else 'prior'].append(z)
    assert len(pools['prior'])>75000 and len(pools['facts'])>=15000 and len(pools['nonce'])>=14000
    assert sum(any(x>=0 for x in z[3]) for z in pools['nonce'])>=5000
    frozen={n:v.detach().clone() for n,v in m.named_parameters() if not v.requires_grad};dst=dict(m.named_parameters());moments={n:copy.deepcopy(o.state[dst[n]]) for n in frozen}
    fset,meta=fresh(a.out.parent/'fresh',tok);base=tc.evaluate(m,*fset);source=tests['source'];spanbase=p.p.assess(m,tok,source);baseline={k:p.assess(m,tok,v) for k,v in tests.items()}
    stages=[]
    for i,lr in enumerate((.0003,.00015,.000075),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,pools,r,2000);step=start+i*2000;cp=a.out/f'response-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for n,v in frozen.items():assert torch.equal(v,dst[n]) and tc.state_equal(moments[n],o.state[dst[n]])
    assert tc.evaluate(m,*fset)==base and p.p.assess(m,tok,source)==spanbase
    results={k:p.assess(m,tok,v) for k,v in tests.items()}
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);p.freeze(x);p.freeze(y)
    train(x,xo,pools,xr,8);train(y,yo,pools,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);p.freeze(y);train(y,yo,pools,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'response-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'response-int8.safetensors');rc.verify_quant(m,a.out/'response-int8.safetensors')
    report={'scope':'neural sequence generation; supervised position alignment only during training; previous tests reused, new nonce templates and starting characters held out','parent_step':start,'selected_step':step,'updates':6000,'pool_counts':{k:len(v) for k,v in pools.items()},'stages':stages,'fresh_holdout':meta,'fresh_fp32':base,'unchanged_span_exact':spanbase['exact'],'baseline_tests':baseline,'tests':results,'int8_tests':{k:p.assess(qm,tok,v) for k,v in tests.items()},'frozen_span_lm_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rows))
    (a.out/'config.json').write_text((a.parent/'config.json').read_text())
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F23_RESPONSE_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','baseline_tests','tests','int8_tests')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('baseline_tests','tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
