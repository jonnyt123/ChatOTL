"""Frozen-parent autoregressive contrastive evidence learning.
Train actual free-form answers plus preference margin on paired fact swaps.
Keep heldout templates and entity pools disjoint from training fixtures."""
import argparse,json,pathlib,random,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation19'));sys.path.insert(0,str(ROOT/'foundation17'))
import tagged as t
import counterfactual as c
from fresh20 import fresh
rc=t.rc;tc=t.tc
def examples(n,seed):
    rng=random.Random(seed);out=[];seen=set()
    names=['Sam','Tom','Lily','Ben','Jack','Anna','Lucy','Ella','Max','Sara','Jim','May','Tim','Rose','Kate','Leo','Amy','Dan','Joe','Bob']
    items=['book','ball','apple','shoe','toy','box','bag','pen','stone','flower','bottle','sock','pear','plate','bowl','rope','drum','map','stick','door']
    places=['house','school','shop','room','park','bedroom','table','shelf','beach','bridge','pond','tree','hill','river','cave','farm']
    while len(out)<2*n:
        a,b=rng.sample(names,2);u,v=rng.sample(items,2);l,m=rng.sample(places,2);k=(len(out)//2)%4
        if k==0:
            x,y=u,v
            def prompt(x,y):return rng.choice([f'{a} picked up the {x} and {b} picked up the {y}. Tell me what {a} picked up.',f'The {x} belongs to {a}; the {y} belongs to {b}. Name the item that belongs to {a}.'])
        elif k==1:
            x,y=l,m
            def prompt(x,y):return rng.choice([f'{a} hid the {u} near the {x}. {b} hid the {v} near the {y}. Find the location of the {u}.',f'The {u} is by the {x}. The {v} is by the {y}. Where should we look for the {u}?'])
        elif k==2:
            x,y=a,b
            def prompt(x,y):return rng.choice([f'{x} took the {u} while {y} took the {v}. Name the person who took the {u}.',f'The {u} was given to {x}; the {v} was given to {y}. Who received the {u}?'])
        else:
            x,y=rng.choice([('soft','hard'),('big','small'),('red','blue'),('new','old'),('heavy','light'),('long','short')])
            def prompt(x,y):return rng.choice([f'{a} saw a {x} {u} and a {y} {v}. Describe the {u} in one word.',f'The {u} looked {x}, but the {v} looked {y}. Which description fits the {u}?'])
        # Same template chosen for both members, not a wording shortcut.
        state=rng.getstate();pa=prompt(x,y);rng.setstate(state);pb=prompt(y,x)
        pa+='\nAnswer:';pb+='\nAnswer:'
        if pa in seen or pb in seen:continue
        seen.update((pa,pb));out.extend([{'kind':'paired_fact','prompt':pa,'answer':x,'foil':y},{'kind':'paired_fact','prompt':pb,'answer':y,'foil':x}])
    return out
def train(m,o,prior,pairs,rng,steps):
    m.train();targets=0;losses=[]
    for i in range(steps):
        rr=[rng.choice(prior) for _ in range(4)];pp=[rng.choice(pairs) for _ in range(4)]
        rr += [a for a,b in pp]+[b for a,b in pp]
        x=torch.tensor([a for a,b in rr]);y=torch.tensor([b for a,b in rr])
        o.zero_grad(set_to_none=True);z=m(x)
        nll=F.cross_entropy(z.reshape(-1,1028),y.reshape(-1),ignore_index=tc.PAD,reduction='none').reshape_as(y)
        valid=y!=tc.PAD;mean=nll.sum(1)/valid.sum(1).clamp_min(1)
        # Correct answer preference over counterfactual foil, with actual SFT.
        loss=.5*mean[:4].mean()+.5*mean[4:8].mean()+.3*F.softplus(.4+mean[4:8]-mean[8:]).mean()
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        targets+=int(valid[:8].sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('CONTRAST_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'positive_response_targets':targets,'contrastive_pairs':steps*4,'last400_loss':sum(losses[-400:])/min(400,len(losses))}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','out','source'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(200071);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=t.Tagged
    for root in (a.parent,a.source):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'tagged-step102640.pt');assert start==102640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'tagged-fp32.safetensors')));rc.verify_quant(m,a.parent/'tagged-int8.safetensors');t.freeze(m)
    frozen={n:v.detach().clone() for n,v in m.named_parameters() if not v.requires_grad}
    moments={n:{k:v.clone() if torch.is_tensor(v) else v for k,v in o.state[p].items()} for n,p in m.named_parameters() if n in frozen}
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prior=t.read_jsonl(a.parent/'instruction-train.jsonl');assert len(prior)==67664
    source=t.read_jsonl(a.source/'source-heldout.jsonl');test=c.cases()
    forbidden={t.norm(v[k]) for v in test for k in ('a','b')}|{t.norm(v['prompt']) for v in source}
    assert not {t.norm(v['prompt']) for v in prior}&forbidden
    new=examples(8000,200071);pairs=[];retained=[]
    for v in new:
        if t.norm(v['prompt']) in forbidden:continue
        a1=t.encoded(tok,[v]);a2=t.encoded(tok,[{**v,'answer':v['foil']}])
        if a1 and a2:pairs.append((a1[0],a2[0]));retained.append(v)
    assert len(pairs)>=15000
    rows=t.encoded(tok,prior)
    fset,meta=fresh(a.out.parent/'fresh',tok);base=tc.evaluate(m,*fset)
    baseline=c.assess(m,tok,test,True);basesource=t.assess(m,tok,source,True);stages=[]
    for i,lr in enumerate((.0004,.0002,.0001),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,rows,pairs,r,1000);step=start+1000*i;cp=a.out/f'tagged-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for n,v in m.named_parameters():
        if n in frozen:assert torch.equal(v,frozen[n]) and tc.state_equal(o.state[v],moments[n])
    assert tc.evaluate(m,*fset)==base
    final=c.assess(m,tok,test,True);finalsource=t.assess(m,tok,source,True)
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);t.freeze(x);t.freeze(y)
    train(x,xo,rows,pairs,xr,8);train(y,yo,rows,pairs,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);t.freeze(y);train(y,yo,rows,pairs,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'tagged-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'tagged-int8.safetensors');rc.verify_quant(m,a.out/'tagged-int8.safetensors')
    report={'scope':'autoregressive free-form answers with paired fact preference loss; heldout F19 diagnostic reused, no claim of general reasoning','parent_step':start,'selected_step':step,'updates':3000,'prior_examples':len(rows),'paired_examples':len(pairs),'stages':stages,'fresh_holdout':meta,'base_fresh':base,'final_fresh':base,'baseline':baseline,'final':final,'int8':c.assess(qm,tok,test,True),'baseline_source':basesource,'final_source':finalsource,'int8_source':t.assess(qm,tok,source,True),'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'paired-train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in retained))
    (a.out/'config.json').write_text((a.parent/'config.json').read_text())
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F20_CONTRAST_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','baseline','final','int8','baseline_source','final_source','int8_source')}|{k:{n:v for n,v in report[k].items() if n!='cases'} for k in ('baseline','final','int8')}|{k:report[k]['exact'] for k in ('baseline_source','final_source','int8_source')}),flush=True)
if __name__=='__main__':main()
