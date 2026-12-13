"""Research-only short-form human instruction continuation; no historical admission."""
import argparse,collections,copy,hashlib,json,pathlib,random,re,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation22'))
import response_continue as p
from fresh34 import fresh
from torch import nn
from facts_grounded30 import Grounded
tc=p.tc;rc=p.rc;t=p.t
class LongResponse(Grounded):
    """Independent response path: 256 input and 96 output tokens; causal path stays 96."""
    def __init__(self,vocab):
        super().__init__(vocab)
        self.response_position=nn.Embedding(256,192)
        nn.init.zeros_(self.response_position.weight)
    def encode_prompt(self,x):
        valid=x!=tc.PAD;idx=valid.sum(1)-1
        # Frozen causal/span encoder uses periodic position initialization.
        # Learned response-specific positions and bidirectional adapter distinguish long inputs.
        with torch.no_grad():
            emb=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device)%96)
            h=self.norm(self.blocks(emb))
            pack=nn.utils.rnn.pack_padded_sequence(torch.cat([emb,h],-1),valid.sum(1).cpu(),batch_first=True,enforce_sorted=False)
            z,_=self.span_rnn(pack);z,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1])
        z=z+self.response_position(torch.arange(x.shape[1],device=x.device))
        pack=nn.utils.rnn.pack_padded_sequence(z,valid.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        a,_=self.response_context(pack);a,_=nn.utils.rnn.pad_packed_sequence(a,batch_first=True,total_length=x.shape[1])
        z=z+self.response_context_projection(a)
        return z,valid,self.response_init(z[torch.arange(len(x)),idx]).tanh().unsqueeze(0)
def migrate(old,oo):
    m=LongResponse(old.vocab);o=tc.optimizer(m);dst=dict(m.named_parameters())
    with torch.no_grad():
        for k,v in old.named_parameters():
            q=dst[k];q.copy_(v);o.state[q]=copy.deepcopy(oo.state[v])
            assert torch.equal(q,v) and tc.state_equal(o.state[q],oo.state[v])
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        x=torch.full((2,96),tc.PAD,dtype=torch.long);x[:,:20]=torch.randint(0,200,(2,20));x[:,0]=tc.BOS
        y=torch.randint(0,200,(2,8));old.eval();m.eval()
        delta=float((old.response(x,y)-m.response(x,y)).abs().max())
        assert delta<1e-5,delta
    return m,o,delta
def long_prompt(tok,s):
    x=[tc.BOS]+tok.encode(s)+[tc.SEP]
    return None if len(x)>256 else x+[tc.PAD]*(256-len(x))
def tensors(rows):
    x,y,z=[torch.tensor(v) for v in zip(*rows)]
    # Do not waste compute on padded suffixes; all valid tokens are preserved.
    return x[:,:int((x!=tc.PAD).sum(1).max())],y[:,:int((z!=tc.PAD).sum(1).max())],z[:,:int((z!=tc.PAD).sum(1).max())]
REV='bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a'
SHA='2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec'
def norm(s):return ' '.join(re.findall(r'\w+',s.casefold()))
def qualify(src,tok,blocked,oldtrain,oldheld):
    assert rc.digest(src)==SHA
    out=[];seen=set(blocked);rejected=collections.Counter();raw=0
    # Near duplicate index over eligible prompt word shingles. Source context
    # groups are kept together, and prompt/answer rows are never truncated.
    index=collections.defaultdict(set);sets=[];contexts={}
    held_ids={v['source_row'] for v in oldheld};train_ids={v['source_row'] for v in oldtrain}
    assert not held_ids&train_ids
    for v in oldheld:
        key=norm(v['prompt']);seen.add(key);words=key.split();sh={tuple(words[i:i+4]) for i in range(max(0,len(words)-3))}
        for w in sh:index[w].add(len(sets))
        sets.append(sh)
    for line in src.open(encoding='utf-8'):
        raw+=1;v=json.loads(line)
        if raw in held_ids:rejected['previous_holdout']+=1;continue
        instr=v['instruction'].strip();ctx=v['context'].strip();ans=v['response'].strip()
        prompt=('Context: '+ctx+'\n' if ctx else '')+instr+'\nAnswer:'
        key=norm(prompt);row={'prompt':prompt,'answer':ans,'kind':'human_'+v['category'],'source_row':raw}
        encoded=p.encode(tok,row)
        if not instr or not ans or not encoded:
            rejected['empty_or_length']+=1;continue
        if key in seen or t.norm(prompt) in blocked or norm(instr) in blocked:
            rejected['duplicate_or_blocked']+=1;continue
        words=key.split();sh={tuple(words[i:i+4]) for i in range(max(0,len(words)-3))}
        matches=set().union(*(index[w] for w in sh)) if sh else set()
        if any(len(sh&sets[i])/max(1,len(sh|sets[i]))>=.8 for i in matches):
            rejected['near_duplicate']+=1;continue
        if ctx and norm(ctx) in contexts:
            rejected['repeated_context']+=1;continue
        if ctx:contexts[norm(ctx)]=raw
        for w in sh:index[w].add(len(sets))
        sets.append(sh);seen.add(key);out.append(row)
    assert raw>=15000
    groups=collections.defaultdict(list)
    for v in out:groups[v['kind']].append(v)
    train=[];test=[]
    for k,rows in sorted(groups.items()):
        rows.sort(key=lambda v:hashlib.sha256((str(v['source_row'])+'\0'+v['prompt']).encode()).digest())
        new=[v for v in rows if v['source_row'] not in train_ids]
        n=max(1,len(new)//5) if len(new)>=10 else 0
        selected={v['source_row'] for v in new[:n]}
        test.extend(v for v in rows if v['source_row'] in selected);train.extend(v for v in rows if v['source_row'] not in selected)
    assert len(train)>=1000 and len(test)>=100 and len({v['kind'] for v in train})>=3
    assert not {norm(v['prompt']) for v in train}&{norm(v['prompt']) for v in test}
    assert not {v['source_row'] for v in train}&{v['source_row'] for v in test}
    assert not {v['source_row'] for v in train+test}&held_ids and not {v['source_row'] for v in test}&train_ids
    return train,test,{'raw_rows':raw,'accepted':len(out),'train_categories':dict(collections.Counter(v['kind'] for v in train)),'test_categories':dict(collections.Counter(v['kind'] for v in test)),'rejected':dict(rejected),'source_sha256':SHA,'revision':REV,'license':'CC-BY-SA-3.0','historical_admission':0,'truncation':False}
def f1(a,b):
    a,b=collections.Counter(norm(a).split()),collections.Counter(norm(b).split())
    return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))
@torch.no_grad()
def assess(m,tok,rows):
    result=p.assess(m,tok,rows);nll=0;targets=0
    m.eval()
    for start in range(0,len(rows),16):
        x,y,z=tensors([p.encode(tok,r) for r in rows[start:start+16]])
        log=m.response(x,y)
        nll+=float(F.nll_loss(log.reshape(-1,1028),z.reshape(-1),ignore_index=tc.PAD,reduction='sum'))
        targets+=int((z!=tc.PAD).sum())
    result['target_nll']=nll/targets;result['targets']=targets
    result['mean_word_f1']=sum(f1(v['prediction'],v['answer']) for v in result['cases'])/len(rows)
    return result
def train(m,o,replay,human,r,steps):
    m.train();targets=0;losses=[]
    cats=sorted(human)
    for i in range(steps):
        rows=[r.choice(replay) for _ in range(8)]+[r.choice(human[r.choice(cats)]) for _ in range(8)]
        x,y,z=tensors(rows)
        o.zero_grad(set_to_none=True);log=m.response(x,y);mask=z!=tc.PAD
        nll=-(log.gather(2,z.unsqueeze(-1)).squeeze(-1)*mask).sum(1)/mask.sum(1)
        eos=log[:,:,tc.EOS];end=z==tc.EOS;internal=mask&~end
        # Explicit endpoint supervision, balanced independently of response length.
        terminal=-eos[end].mean();premature=-torch.log1p(-eos[internal].exp().clamp(max=1-1e-6)).mean()
        loss=.5*nll[:8].mean()+.5*nll[8:].mean()+.25*terminal+.15*premature
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        targets+=int(mask.sum());losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F39_HUMAN_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'human_exposures':steps*8,'replay_exposures':steps*8,'targets':targets,'last_loss':sum(losses[-400:])/min(400,len(losses))}
def main():
    a=argparse.ArgumentParser()
    for n in ('parent','replay','previous','out'):a.add_argument(n,type=pathlib.Path)
    a=a.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(290091);torch.use_deterministic_algorithms(True)
    tc.CONTEXT=96;tc.Model=LongResponse
    for l in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'response-step174640.pt');assert start==174640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'response-fp32.safetensors')));rc.verify_quant(m,a.parent/'response-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prev=json.loads((a.parent/'benchmark.json').read_text());tests={k:d['cases'] for k,d in prev['legacy_final'].items()}
    for l in (a.replay/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.replay/n)==h
    prior=t.read_jsonl(a.replay/'training.jsonl')
    blocked={norm(v['prompt']) for v in prior}|{t.norm(v['prompt']) for v in prior}|{norm(v['prompt']) for rr in tests.values() for v in rr}|{t.norm(v['prompt']) for rr in tests.values() for v in rr}
    for l in (a.previous/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.previous/n)==h
    oldtrain=t.read_jsonl(a.previous/'human-train.jsonl');oldheld=t.read_jsonl(a.previous/'human-test.jsonl')
    p.prompt=long_prompt;p.MAX=96
    rows=t.read_jsonl(a.parent/'human-train.jsonl');held=t.read_jsonl(a.parent/'human-test.jsonl');meta=prev['data'];delta=0.0
    assert len(rows)==3648 and len(held)==675
    assert not {v['source_row'] for v in rows}&{v['source_row'] for v in held+oldheld}
    assert not {norm(v['prompt']) for v in rows}&{norm(v['prompt']) for v in held+oldheld}
    # Previously evaluated holdouts are regression sets, not new independent evidence.
    replay=[z for v in prior if (z:=p.encode(tok,v)) is not None]
    assert len(replay)>=95000
    # Selection is a held-back subset of prior training, not an independent holdout.
    ordered=sorted(rows,key=lambda v:hashlib.sha256(('F39:'+str(v['source_row'])).encode()).digest())
    select=ordered[:384];training=ordered[384:];assert not {v['source_row'] for v in select}&{v['source_row'] for v in training}
    human=collections.defaultdict(list)
    for v in training:human[v['kind']].append(p.encode(tok,v))
    fset,fmeta=fresh(a.out.parent/'fresh',tok);causal=tc.evaluate(m,*fset);span=p.p.assess(m,tok,tests['source'])
    p.freeze(m);dst=dict(m.named_parameters());frozen={k:v.detach().clone() for k,v in dst.items() if not v.requires_grad};moments={k:copy.deepcopy(o.state[dst[k]]) for k in frozen}
    baseline=assess(m,tok,held);prior_human_baseline=assess(m,tok,oldheld);oldbase={k:p.assess(m,tok,v) for k,v in tests.items()}
    stages=[];selbase=assess(m,tok,select)
    for i,lr in enumerate((.000025,.000015,.000008),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,replay,human,r,2000);step=start+i*2000;cp=a.out/f'response-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        sel=assess(m,tok,select);stages.append({'training':tr,'step':step,'checkpoint':cp.name,'selection':{k:v for k,v in sel.items() if k!='cases'}})
    eligible=[v for v in stages if v['selection']['eos']>=selbase['eos'] and v['selection']['target_nll']<=selbase['target_nll']*1.01]
    best=max(eligible or stages,key=lambda v:(v['selection']['mean_word_f1'],v['selection']['exact'],-v['selection']['target_nll']))
    cp=a.out/best['checkpoint'];m,o,r,step=tc.load_checkpoint(cp);p.freeze(m);dst=dict(m.named_parameters())
    for k,v in frozen.items():assert torch.equal(v,dst[k]) and tc.state_equal(moments[k],o.state[dst[k]])
    assert tc.evaluate(m,*fset)==causal and p.p.assess(m,tok,tests['source'])==span
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);p.freeze(x);p.freeze(y)
    train(x,xo,replay,human,xr,8);train(y,yo,replay,human,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);p.freeze(y);train(y,yo,replay,human,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'response-fp32.safetensors'));qm=tc.quantize(m,a.out/'response-int8.safetensors');rc.verify_quant(m,a.out/'response-int8.safetensors')
    report={'scope':'termination-aware continuation on retained licensed instructions; previously evaluated holdouts are regression sets; no new data admission or human preference claim','migration_max_logit_delta':delta,'data':meta,'updates':6000,'selected_step':step,'stages':stages,'selection_baseline':{k:v for k,v in selbase.items() if k!='cases'},'selection_gate_passed':bool(eligible),'selection_scope':'384 prior training rows held back in this continuation only','baseline':baseline,'final':assess(m,tok,held),'int8':assess(qm,tok,held),'prior_human_baseline':prior_human_baseline,'prior_human_final':assess(m,tok,oldheld),'legacy_baseline':oldbase,'legacy_final':{k:p.assess(m,tok,v) for k,v in tests.items()},'fresh_causal':causal,'fresh_holdout':fmeta,'frozen_parent_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    for name,rr in [('human-train',rows),('human-selection',select),('human-current-train',training),('human-test',held)]:
        (a.out/(name+'.jsonl')).write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in rr))
    (a.out/'ATTRIBUTION.txt').write_text('Databricks Dolly 15k, Databricks, https://huggingface.co/datasets/databricks/databricks-dolly-15k\nCC BY-SA 3.0 Unported: https://creativecommons.org/licenses/by-sa/3.0/\nRevision '+REV+'\nDerived JSONL: filtered untruncated rows within 256 input and 96 output tokens, reformatted prompts, deduplicated and partitioned; distributed under CC BY-SA 3.0. Research model is not approved for production.\n')
    (a.out/'config.json').write_text(json.dumps(json.loads((a.parent/'config.json').read_text())|{'response_architecture':'LongResponse','response_context':256,'response_max_tokens':96,'causal_context':96},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F39_HUMAN_RESULT',json.dumps({'data':meta,'updates':6000,'metrics':{k:{a:b for a,b in report[k].items() if a!='cases'} for k in ('baseline','final','int8')}}),flush=True)
if __name__=='__main__':main()
