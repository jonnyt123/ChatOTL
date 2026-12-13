"""Foundation27 complete-pair counterfactual sequence training, frozen causal/span paths."""
import argparse,copy,json,pathlib,random,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation22'))
import response_continue as p
from fresh34 import fresh
tc=p.tc;rc=p.rc;t=p.t
from torch import nn
class Grounded(p.Response):
    """Trainable query-conditioned recurrent encoder, separate from the frozen LM/span path."""
    def __init__(self,vocab):
        super().__init__(vocab)
        self.response_context=nn.GRU(192,96,batch_first=True,bidirectional=True)
        self.response_context_projection=nn.Linear(192,192)
        nn.init.zeros_(self.response_context_projection.weight)
        nn.init.zeros_(self.response_context_projection.bias)
    def encode_prompt(self,x):
        z,valid,_=super().encode_prompt(x)
        pack=nn.utils.rnn.pack_padded_sequence(z,valid.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        a,_=self.response_context(pack)
        a,_=nn.utils.rnn.pad_packed_sequence(a,batch_first=True,total_length=x.shape[1])
        z=z+self.response_context_projection(a)
        idx=valid.sum(1)-1
        return z,valid,self.response_init(z[torch.arange(len(x)),idx]).tanh().unsqueeze(0)
    def attention_loss(self,x,y,target):
        z,valid,initial=self.encode_prompt(x)
        h,_=self.response_rnn(self.embed(y).detach(),initial)
        scores=self.response_q(h)@self.response_k(z).transpose(1,2)/128**.5
        allowed=valid&(x!=tc.BOS)&(x!=tc.SEP)
        log=scores.masked_fill(~allowed[:,None,:],-torch.inf).log_softmax(-1)
        # Supervise only tokens that can actually be copied; no artificial answer at inference.
        match=(target[:,:,None]==x[:,None,:])&allowed[:,None,:]
        eligible=match.any(-1)&(target!=tc.PAD)&(target!=tc.EOS)
        # Avoid all -inf reductions and their NaN gradients on non-copyable targets.
        if not eligible.any():return log[allowed[:,None,:].expand_as(log)].sum()*0
        selected=log[eligible];matches=match[eligible]
        return -selected.masked_fill(~matches,-torch.inf).logsumexp(-1).mean()
def migrate(old,oo):
    m=Grounded(old.vocab);o=tc.optimizer(m);dst=dict(m.named_parameters())
    with torch.no_grad():
        for k,v in old.named_parameters():
            q=dst[k];q.copy_(v);o.state[q]=copy.deepcopy(oo.state[v])
            assert torch.equal(q,v) and tc.state_equal(o.state[q],oo.state[v])
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        x=torch.full((2,96),tc.PAD,dtype=torch.long);x[:,:16]=torch.randint(0,200,(2,16));x[:,0]=tc.BOS
        y=torch.randint(0,200,(2,8))
        old.eval();m.eval()
        delta=float((old.response(x,y)-m.response(x,y)).abs().max())
        assert delta<1e-5,delta
    return m,o,delta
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
def composed(n,seed,held):
    """Two facts worlds per pair; independent lexical and paraphrase groups.
    Include two/three-hop links and literal code copying, no answer templates at inference."""
    r=random.Random(seed);rows=[];seen=set()
    names=('Nora','Hugo','Zara','Milo','Cora','Jude','Nell','Otis') if held else ('Amy','Ben','Carl','Dan','Eva','Finn','Gail','Hank','Iris','Jack','Kim','Leo')
    items=('gem','ring','shell','drum','bell','kite') if held else ('key','pen','cup','coin','hat','book','ball','bag')
    boxes=('crate','jar','case','chest','tin','sack') if held else ('box','basket','bin','pot','pack','drawer')
    places=('pier','mill','barn','cove','inn','hill') if held else ('park','room','shop','yard','hall','shed','school','garden')
    while len(rows)<2*n:
        a,b=r.sample(names,2);u,v=r.sample(items,2);c,d=r.sample(boxes,2);x,y=r.sample(places,2)
        task=(len(rows)//2)%4;order=r.randrange(2);target=r.randrange(2)
        if task==0:
            if held:
                render=lambda X,Y: [f'{a} holds {X}.',f'{b} holds {Y}.']
                question=f'Identify what belongs to {(a,b)[target]}.'
            else:
                render=lambda X,Y: [f'{a} owns the {X}.',f'{b} owns the {Y}.']
                question=r.choice([f'What does {(a,b)[target]} own?',f'Name the item for {(a,b)[target]}.'])
            x,y=u,v
        elif task==1:
            render=lambda X,Y:[f'{a} has the {u}.',f'{b} has the {v}.',f'{u} is at {X}.',f'{v} is at {Y}.']
            question=f'Locate the possession of {(a,b)[target]}.' if held else f'Where is {(a,b)[target]}\'s item?'
        elif task==2:
            render=lambda X,Y:[f'{a}: {u}.',f'{b}: {v}.',f'{u} in {c}.',f'{v} in {d}.',f'{c} at {X}.',f'{d} at {Y}.']
            question=f'Find the site of {(a,b)[target]}\'s possession.' if held else f'Where is {(a,b)[target]}\'s item?'
        else:
            alphabet='QXZV79' if held else 'ABCDEF23456'
            x,y=(''.join(r.choices(alphabet,k=5)) for _ in range(2))
            if x==y:continue
            render=lambda X,Y:[f'{a} code: {X}.',f'{b} code: {Y}.']
            question=f'Transcribe only the identifier for {(a,b)[target]}.' if held else f'Copy {(a,b)[target]}\'s code exactly.'
        def prompt(X,Y):
            facts=render(X,Y)
            if order:facts=facts[::-1]
            return ' '.join(facts)+' '+question+'\nAnswer:'
        q,s=prompt(x,y),prompt(y,x)
        if q==s or q in seen or s in seen:continue
        correct,wrong=(x,y) if target==0 else (y,x)
        seen.update((q,s));rows.extend([{'prompt':q,'answer':correct,'wrong':wrong,'kind':'new_pair','task':task},{'prompt':s,'answer':wrong,'wrong':correct,'kind':'new_pair','task':task}])
    return rows

def pair_penalty(positive,negative):
    # Each consecutive pair contains both factual worlds, in fixed order.
    # Optimize the weaker margin rather than allowing an easy half to hide failure.
    margins=(positive-negative).reshape(-1,2)
    return .5*F.softplus(1-margins).mean()+.5*F.softplus(1-margins.min(dim=1).values).mean()

def arithmetic33(held):
    # Canonical unordered addition operands; subtraction keeps operand order.
    # Hold out operand combinations AND prompt wording from this new curriculum.
    rows=[]
    for op in ('add','sub'):
        for a in range(1,41):
            for b in range(1,a+1):
                split=int(__import__('hashlib').sha256(f'{op}:{a}:{b}'.encode()).hexdigest()[:8],16)%5==0
                if split!=held:continue
                ans=a+b if op=='add' else a-b
                if held:
                    prompts=[f'Evaluate {a} plus {b}. Return only the result.' if op=='add' else f'Evaluate {a} minus {b}. Return only the result.']
                else:
                    prompts=[f'Calculate {a} + {b}.' if op=='add' else f'Calculate {a} - {b}.',
                             f'Add {b} to {a}.' if op=='add' else f'Take {b} away from {a}.']
                for q in prompts:rows.append({'prompt':q+'\nAnswer:','answer':str(ans),'kind':'arithmetic33','operand_key':f'{op}:{a}:{b}'})
    return rows

def train(m,o,replay,pairs,rng,steps):
    m.train();tokens=0;losses=[]
    for i in range(steps):
        rr=[rng.choice(replay[0]) for _ in range(4)]+[rng.choice(replay[1]) for _ in range(4)]
        ps=[half for pair in [rng.choice(pairs) for _ in range(4)] for half in pair]
        rr.extend(a for a,b in ps)
        x,y,z=[torch.tensor(v) for v in zip(*rr)]
        wy,wz=[torch.tensor(v) for v in zip(*[(b[1],b[2]) for a,b in ps])]
        o.zero_grad(set_to_none=True)
        pred=m.response(x,y)
        def seq(log,target):
            mask=target!=tc.PAD
            return (log.gather(2,target.unsqueeze(-1)).squeeze(-1)*mask).sum(1)/mask.sum(1)
        positive=seq(pred,z)
        # Compare both counterfactual answers at their FIRST differing token.
        # Shared autoregressive prefix eliminates different-length sequence bias.
        different=z[8:]!=wz
        assert different.any(dim=1).all()
        pos=different.int().argmax(dim=1);idx=torch.arange(len(pos))
        assert (z[8:][idx,pos]!=tc.PAD).all() and (wz[idx,pos]!=tc.PAD).all()
        first=pred[8:][idx,pos]
        a=first.gather(1,z[8:][idx,pos,None]).squeeze(1)
        b=first.gather(1,wz[idx,pos,None]).squeeze(1)
        worst_nll=(-positive[8:]).reshape(-1,2).max(dim=1).values.mean()
        loss=-positive.mean()+.15*pair_penalty(a,b)+.10*worst_nll+.25*m.attention_loss(x[8:],y[8:],z[8:])
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        tokens+=int((z!=tc.PAD).sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F38_FACT_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'example_exposures':steps*16,'response_targets':tokens,'contrastive_examples':steps*8,'complete_pair_exposures':steps*4,'last400_loss':sum(losses[-400:])/min(400,len(losses))}

def assess(m,tok,rows):
    q=p.assess(m,tok,rows)
    if rows and rows[0]['kind']=='new_pair':
        q['both_correct_pairs']=sum(q['cases'][i]['exact'] and q['cases'][i+1]['exact'] for i in range(0,len(rows),2))
        q['by_task']={str(k):{'exact':sum(v['exact'] for v in q['cases'] if v['task']==k),'total':sum(v['task']==k for v in q['cases'])} for k in range(4)}
    return q
def main():
    a=argparse.ArgumentParser();a.add_argument('parent',type=pathlib.Path);a.add_argument('replay',type=pathlib.Path);a.add_argument('out',type=pathlib.Path);a=a.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(250071);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=Grounded
    for l in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'response-step198640.pt');assert start==198640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'response-fp32.safetensors')));rc.verify_quant(m,a.parent/'response-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prev=json.loads((a.parent/'benchmark.json').read_text());tests={k:d['cases'] for k,d in prev['tests'].items()}
    prior_pairs=t.read_jsonl(a.parent/'new-training.jsonl')
    assert len(prior_pairs)%2==0
    for l in (a.replay/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.replay/n)==h
    prior=t.read_jsonl(a.replay/'training.jsonl')
    used={t.norm(v['prompt']) for rr in tests.values() for v in rr}
    used.update(t.norm(v['prompt']) for v in prior+prior_pairs)
    for key,gen,seed in (('foundation38_direct',fixtures,380074),('foundation38_composed',composed,380076)):
        novel=[]
        candidate=gen(1024,seed,True)
        for i in range(0,len(candidate),2):
            group=candidate[i:i+2];keys={t.norm(v['prompt']) for v in group}
            if len(keys)==2 and not keys&used and all(p.encode(tok,v) is not None for v in group):novel.extend(group);used.update(keys)
            if len(novel)==512:break
        assert len(novel)==512,key
        tests[key]=novel
    train_ar=arithmetic33(False);test_ar=arithmetic33(True)
    assert not {v['operand_key'] for v in train_ar}&{v['operand_key'] for v in test_ar}
    assert {v['operand_key'] for v in tests['arithmetic33']}=={v['operand_key'] for v in test_ar}
    # Preserve the previously isolated operand regression set unchanged.
    blocked={t.norm(v['prompt']) for rr in tests.values() for v in rr}
    replay=[];source_replay=[];seen=set()
    for v in prior:
        key=t.norm(v['prompt']);z=p.encode(tok,v)
        if z and key not in blocked and key not in seen and v['kind']!='arithmetic':seen.add(key);replay.append(z)
        if z is not None and key not in blocked and v['kind'] in ('source','counterfactual','copy','position','mapping','neighbor','paired_fact','novel_fact'):source_replay.append(z)
    assert len(replay)>=95000
    # Legacy arithmetic excluded from replay to keep new operand holdout isolated from this continuation.
    ar=[p.encode(tok,v) for v in train_ar if t.norm(v['prompt']) not in blocked]
    assert len(ar)>=2000 and all(z is not None for z in ar)
    assert len(source_replay)>=1000
    replay_count=len(replay);replay=(replay,source_replay)
    pairs=[];new=[]
    rows=prior_pairs+fixtures(8000,380073,False)+composed(16000,380075,False)
    for i in range(0,len(rows),2):
        group=rows[i:i+2];assert len(group)==2
        assert group[0]['answer']==group[1]['wrong'] and group[1]['answer']==group[0]['wrong']
        keys=[t.norm(v['prompt']) for v in group]
        if len(set(keys))!=2 or any(k in blocked or k in seen for k in keys):continue
        encoded=[(p.encode(tok,v),p.encode(tok,{**v,'answer':v['wrong']})) for v in group]
        if any(z is None or w is None for z,w in encoded):continue
        seen.update(keys);pairs.append(tuple(encoded));new.extend(group)
    assert len(pairs)>=24000 and not seen&blocked
    assert len(new)>len(prior_pairs)
    delta=0.0 # identical architecture, no migration
    p.freeze(m);dst=dict(m.named_parameters());frozen={k:v.detach().clone() for k,v in dst.items() if not v.requires_grad};moments={k:copy.deepcopy(o.state[dst[k]]) for k in frozen}
    fset,meta=fresh(a.out.parent/'fresh',tok);base=tc.evaluate(m,*fset);spanbase=p.p.assess(m,tok,tests['source'])
    baseline={k:assess(m,tok,v) for k,v in tests.items()}
    stages=[]
    for i,lr in enumerate((.000035,.00002,.000012,.000006),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,replay,pairs,r,3000);step=start+3000*i;cp=a.out/f'response-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for k,v in frozen.items():assert torch.equal(v,dst[k]) and tc.state_equal(moments[k],o.state[dst[k]])
    assert tc.evaluate(m,*fset)==base and p.p.assess(m,tok,tests['source'])==spanbase
    results={k:assess(m,tok,v) for k,v in tests.items()}
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);p.freeze(x);p.freeze(y)
    train(x,xo,replay,pairs,xr,8);train(y,yo,replay,pairs,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);p.freeze(y);train(y,yo,replay,pairs,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'response-fp32.safetensors'));qm=tc.quantize(m,a.out/'response-int8.safetensors');rc.verify_quant(m,a.out/'response-int8.safetensors')
    report={'scope':'grounded complete-pair continuation with source/counterfactual replay emphasis; arithmetic holdout retained, arithmetic training paused','migration_max_logit_delta':delta,'parent_step':start,'selected_step':step,'updates':12000,'replay_examples':replay_count,'arithmetic_training_examples':0,'source_replay_examples':len(source_replay),'arithmetic_operand_disjoint_current_batch':True,'new_examples':2*len(pairs),'distinct_complete_pairs':len(pairs),'stages':stages,'fresh_holdout':meta,'fresh_fp32':base,'unchanged_span_exact':spanbase['exact'],'baseline_tests':baseline,'tests':results,'int8_tests':{k:assess(qm,tok,v) for k,v in tests.items()},'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'arithmetic-train.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in train_ar));(a.out/'new-training.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in new));(a.out/'config.json').write_text(json.dumps(json.loads((a.parent/'config.json').read_text())|{'response_architecture':'Grounded','query_context_adapter':'bidirectional GRU 192 to 192 residual'},indent=2)+'\n');(a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F38_FACT_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','baseline_tests','tests','int8_tests')}|{k:{n:{a:b for a,b in d.items() if a!='cases'} for n,d in report[k].items()} for k in ('baseline_tests','tests','int8_tests')}),flush=True)
if __name__=='__main__':main()
