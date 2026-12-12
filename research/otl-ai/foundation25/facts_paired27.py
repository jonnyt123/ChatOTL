"""Foundation27 complete-pair counterfactual sequence training, frozen causal/span paths."""
import argparse,copy,json,pathlib,random,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation22'))
import response_continue as p
from fresh25 import fresh
tc=p.tc;rc=p.rc;t=p.t
def fixtures(n,seed,held):
    rng=random.Random(seed);out=[];seen=set()
    names=('Mabel','Edwin','Ivy','Leon','Dora','Hank','Rita','Owen') if held else ('Sam','Tom','Lily','Ben','Jack','Anna','Lucy','Ella','Max','Sara','Jim','May','Tim','Rose','Kate','Leo')
    objects=('comb','flute','bead','fork','lamp','glove','sock','map') if held else ('book','ball','coin','cup','key','hat','spoon','pencil','apple','shoe','toy','box','bag','pen','stone','flower')
    places=('dock','cave','beach','farm','gate','bridge') if held else ('garden','house','school','shop','room','park','kitchen','yard','bedroom','table','shelf','door')
    attempts=0
    while len(out)<2*n:
        attempts+=1;assert attempts<100*n
        a,b=rng.sample(names,2);u,v=rng.sample(objects,2);l,m=rng.sample(places,2);k=(len(out)//2)%3;reverse=rng.randrange(2)
        if k==0:
            x,y=u,v
            def render(X,Y):
                c=[f'{a} found the {X}.',f'{b} found the {Y}.']
                if reverse:c.reverse()
                q=f'Which object did {a} discover?' if held else rng.choice([f'What did {a} find?',f'Name the item found by {a}.'])
                return ' '.join(c)+' '+q+'\nAnswer:'
        elif k==1:
            x,y=l,m
            def render(X,Y):
                c=[f'{a} went to the {X}.',f'{b} went to the {Y}.']
                if reverse:c.reverse()
                return ' '.join(c)+(f' Where was {a} headed?' if held else f' Give the destination of {a}.')+'\nAnswer:'
        else:
            x,y=l,m
            def render(X,Y):
                c=[f'{a} has the {u}.',f'{b} has the {v}.',f'The {u} is in the {X}.',f'The {v} is in the {Y}.']
                if reverse:c=c[2:]+c[:2]
                return ' '.join(c)+(f' Where is the object belonging to {a}?' if held else f' Where is {a}\'s item?')+'\nAnswer:'
        # Restore RNG so paired prompts differ only in the facts.
        state=rng.getstate();q=render(x,y);rng.setstate(state);r=render(y,x)
        if q==r or q in seen or r in seen:continue
        seen.update((q,r));out.extend([{'prompt':q,'answer':x,'wrong':y,'kind':'new_pair','task':k},{'prompt':r,'answer':y,'wrong':x,'kind':'new_pair','task':k}])
    return out
def pair_penalty(positive,negative):
    # Each consecutive pair contains both factual worlds, in fixed order.
    # Optimize the weaker margin rather than allowing an easy half to hide failure.
    margins=(positive-negative).reshape(-1,2)
    return F.softplus(.5-margins.min(dim=1).values).mean()

def train(m,o,replay,pairs,rng,steps):
    m.train();tokens=0;losses=[]
    for i in range(steps):
        rr=[rng.choice(replay) for _ in range(8)]
        ps=[half for pair in [rng.choice(pairs) for _ in range(4)] for half in pair]
        rr.extend(a for a,b in ps)
        x,y,z=[torch.tensor(v) for v in zip(*rr)]
        wy,wz=[torch.tensor(v) for v in zip(*[(b[1],b[2]) for a,b in ps])]
        o.zero_grad(set_to_none=True)
        pred=m.response(x,y)
        def seq(log,target):
            mask=target!=tc.PAD
            return (log.gather(2,target.unsqueeze(-1)).squeeze(-1)*mask).sum(1)/mask.sum(1)
        positive=seq(pred,z);negative=seq(m.response(x[8:],wy),wz)
        worst_nll=(-positive[8:]).reshape(-1,2).max(dim=1).values.mean()
        loss=F.nll_loss(pred.reshape(-1,1028),z.reshape(-1),ignore_index=tc.PAD)+.25*pair_penalty(positive[8:],negative)+.25*worst_nll
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        tokens+=int((z!=tc.PAD).sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F27_FACT_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'example_exposures':steps*16,'response_targets':tokens,'contrastive_examples':steps*8,'complete_pair_exposures':steps*4,'last400_loss':sum(losses[-400:])/min(400,len(losses))}

def assess(m,tok,rows):
    q=p.assess(m,tok,rows)
    if rows and rows[0]['kind']=='new_pair':
        q['both_correct_pairs']=sum(q['cases'][i]['exact'] and q['cases'][i+1]['exact'] for i in range(0,len(rows),2))
        q['by_task']={str(k):{'exact':sum(v['exact'] for v in q['cases'] if v['task']==k),'total':sum(v['task']==k for v in q['cases'])} for k in range(3)}
    return q
def main():
    a=argparse.ArgumentParser();a.add_argument('parent',type=pathlib.Path);a.add_argument('out',type=pathlib.Path);a=a.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(250071);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=p.Response
    for l in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'response-step150640.pt');assert start==150640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'response-fp32.safetensors')));rc.verify_quant(m,a.parent/'response-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prev=json.loads((a.parent/'benchmark.json').read_text());tests={k:d['cases'] for k,d in prev['tests'].items()}
    tests['new_pair']=fixtures(256,250074,True)
    used={t.norm(v['prompt']) for rr in tests.values() for v in rr}
    candidates=fixtures(512,270074,True);novel=[]
    for i in range(0,len(candidates),2):
        group=candidates[i:i+2];keys={t.norm(v['prompt']) for v in group}
        if len(keys)==2 and not keys&used:novel.extend(group);used.update(keys)
        if len(novel)==512:break
    assert len(novel)==512
    tests['independent_pair']=novel
    blocked={t.norm(v['prompt']) for rr in tests.values() for v in rr}
    prior=t.read_jsonl(a.parent/'training.jsonl')
    replay=[];seen=set()
    for v in prior:
        key=t.norm(v['prompt']);z=p.encode(tok,v)
        if z and key not in blocked and key not in seen:seen.add(key);replay.append(z)
    assert len(replay)>=95000
    pairs=[];new=[]
    rows=fixtures(12000,250073,False)
    for i in range(0,len(rows),2):
        group=rows[i:i+2];assert len(group)==2
        assert group[0]['answer']==group[1]['wrong'] and group[1]['answer']==group[0]['wrong']
        keys=[t.norm(v['prompt']) for v in group]
        if len(set(keys))!=2 or any(k in blocked or k in seen for k in keys):continue
        encoded=[(p.encode(tok,v),p.encode(tok,{**v,'answer':v['wrong']})) for v in group]
        if any(z is None or w is None for z,w in encoded):continue
        seen.update(keys);pairs.append(tuple(encoded));new.extend(group)
    assert len(pairs)>=9000 and not seen&blocked
    p.freeze(m);dst=dict(m.named_parameters());frozen={k:v.detach().clone() for k,v in dst.items() if not v.requires_grad};moments={k:copy.deepcopy(o.state[dst[k]]) for k in frozen}
    fset,meta=fresh(a.out.parent/'fresh',tok);base=tc.evaluate(m,*fset);spanbase=p.p.assess(m,tok,tests['source'])
    baseline={k:assess(m,tok,v) for k,v in tests.items()}
    stages=[]
    for i,lr in enumerate((.00025,.00012,.00006),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,replay,pairs,r,2000);step=start+2000*i;cp=a.out/f'response-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for k,v in frozen.items():assert torch.equal(v,dst[k]) and tc.state_equal(moments[k],o.state[dst[k]])
    assert tc.evaluate(m,*fset)==base and p.p.assess(m,tok,tests['source'])==spanbase
    results={k:assess(m,tok,v) for k,v in tests.items()}
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);p.freeze(x);p.freeze(y)
    train(x,xo,replay,pairs,xr,8);train(y,yo,replay,pairs,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);p.freeze(y);train(y,yo,replay,pairs,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'response-fp32.safetensors'));qm=tc.quantize(m,a.out/'response-int8.safetensors');rc.verify_quant(m,a.out/'response-int8.safetensors')
    report={'scope':'synthetic matched facts and two-hop location tasks; old tests reused; novel templates/entities reserved; sequence generation not general reasoning','parent_step':start,'selected_step':step,'updates':6000,'replay_examples':len(replay),'new_examples':2*len(pairs),'distinct_complete_pairs':len(pairs),'stages':stages,'fresh_holdout':meta,'fresh_fp32':base,'unchanged_span_exact':spanbase['exact'],'baseline_tests':baseline,'tests':results,'int8_tests':{k:assess(qm,tok,v) for k,v in tests.items()},'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'new-training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in new));(a.out/'config.json').write_text((a.parent/'config.json').read_text());(a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F27_FACT_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','baseline_tests','tests','int8_tests')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('baseline_tests','tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
