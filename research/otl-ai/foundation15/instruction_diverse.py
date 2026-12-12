"""Lexically diverse instruction repair with source-derived vocabulary and heldout compositional groups.
Response-only causal supervision mixed with story replay. No authored benchmark
examples enter the training set. This is not a general-purpose instruction corpus.
"""
import argparse,hashlib,json,pathlib,random,sys,math,re
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation13'));import resume_control as rc
sys.path.insert(0,str(ROOT/'foundation14'));import diagnostics as diag
from independent_eval import free_answer,norm,score
from corpus import load as load_corpus
tc=rc.tc
def vocabulary(stories,tok,authored):
    from collections import Counter
    counts=Counter()
    for i in range(0,len(stories),max(1,len(stories)//12000)):
        counts.update(re.findall(r'\b[a-z]{4,10}\b',tok.decode(list(stories[i][1:-1])).lower()))
    forbidden={norm(r['answer']) for r in authored}|{norm(r['foil']) for r in authored}
    # Earlier instruction heldout lexical items remain outside the new candidate pool.
    forbidden.update('pebble acorn button shell feather stone leaf coin violet amber silver gold jude wren seth faye'.split())
    pool=[w for w,n in sorted(counts.items(),key=lambda x:(-x[1],x[0])) if n>=10 and w not in forbidden][:1800]
    assert len(pool)>=1000,len(pool)
    random.Random(150151).shuffle(pool)
    return pool[:-160],pool[-160:]
def dataset(tok,lex,test=False,shared=False):
    rng=random.Random(150159 if test else 150158)
    out=[];seen=set();target=160 if test else 32000
    copy_train=['Copy this word: {}.\nAnswer:','Say only {}.\nAnswer:','Respond with the following word: {}.\nAnswer:','Output {} and nothing else.\nAnswer:','Repeat {} once.\nAnswer:','Type the word {}.\nAnswer:','Please write {}.\nAnswer:','Your word is {}. Repeat it.\nAnswer:']
    copy_test=['The required reply is {}. Give it alone.\nAnswer:','Return this term without commentary: {}.\nAnswer:']
    pos_train=['{} | {} | {}. Which word is {}?\nAnswer:','Give the {} word of: {}.\nAnswer:','From this list, pick item {}: {}.\nAnswer:','Select the {} item in "{}".\nAnswer:']
    pos_test=['Identify the {} entry in this sequence: {}.\nAnswer:','Read "{}". Provide its {} term.\nAnswer:']
    map_train=['A: {}. B: {}. C: {}. What is {}?\nAnswer:','Key A holds {}. Key B holds {}. Key C holds {}. Give {}.\nAnswer:','Match {} to its value. A={} B={} C={}\nAnswer:','{} is assigned to A, {} to B, {} to C. Find {}.\nAnswer:']
    map_test=['Entries: A={}, B={}, C={}. Retrieve the value for {}.\nAnswer:','Read the assignments A:{}, B:{}, C:{}. Return {} only.\nAnswer:']
    labels=('A','B','C');ordinals=('first','second','third')
    while len(out)<target:
        kind=('copy','position','mapping','before')[len(out)%4]
        a,b,c=rng.sample(lex,3);idx=rng.randrange(3);vals=(a,b,c)
        if kind=='copy':
            prompt=rng.choice(copy_test if test and not shared else copy_train).format(a);answer=a
        elif kind=='position':
            seq=' '.join(vals)
            if test and not shared:
                t=rng.randrange(2);prompt=pos_test[t].format(ordinals[idx],seq) if t==0 else pos_test[t].format(seq,ordinals[idx])
            else:
                t=rng.randrange(4)
                prompt=(pos_train[t].format(a,b,c,ordinals[idx]) if t==0 else pos_train[t].format(ordinals[idx],seq) if t in (1,3) else pos_train[t].format(idx+1,seq))
            answer=vals[idx]
        elif kind=='mapping':
            if test and not shared:prompt=rng.choice(map_test).format(a,b,c,labels[idx])
            else:
                t=rng.randrange(4);prompt=map_train[t].format(labels[idx],a,b,c) if t==2 else map_train[t].format(a,b,c,labels[idx])
            answer=vals[idx]
        else:
            if test and not shared:prompt=f'In "{a} {b} {c}", which term precedes {c}?\nAnswer:'
            else:prompt=rng.choice([f'Which word comes before {c} in "{a} {b} {c}"?\nAnswer:',f'Find the word immediately before {c}: {a} {b} {c}.\nAnswer:',f'{a} {b} {c}. What word follows {a}?\nAnswer:'])
            answer=b
        key=norm(prompt)
        if key in seen:continue
        if len([tc.BOS]+tok.encode(prompt)+tok.encode(' '+answer)+[tc.EOS])>97:continue
        seen.add(key);out.append({'kind':kind,'prompt':prompt,'answer':answer})
        # Copy has a finite number of prompts: after the lexical pool is saturated,
        # use compositional cases instead of inflating the count with duplicates.
        if not test and len(out)==16000:copy_train+=['Give me {}.\nAnswer:','The token to reproduce is {}.\nAnswer:','Write just {}.\nAnswer:','Use {} as your entire response.\nAnswer:']
    assert len(seen)==target
    return out
def make_rows(tok,rows):
    out=[]
    for r in rows:
        p=[tc.BOS]+tok.encode(r['prompt']);a=tok.encode(' '+r['answer'])+[tc.EOS]
        if len(p)+len(a)>97:continue
        ids=p+a;x=ids[:-1];y=ids[1:]
        y[:len(p)-1]=[tc.PAD]*(len(p)-1)
        x=x+[tc.PAD]*(96-len(x));y=y+[tc.PAD]*(96-len(y))
        assert sum(k!=tc.PAD for k in y)==len(a)
        out.append((x,y))
    return out
@torch.no_grad()
def assess(m,tok,rows):
    m.eval();metrics={};details=[]
    for r in rows:
        pred=free_answer(m,tok,r['prompt'],96)
        exact=norm(pred)==norm(r['answer'])
        d=metrics.setdefault(r['kind'],{'n':0,'exact':0})
        d['n']+=1;d['exact']+=exact
        details.append({**r,'generated':pred,'exact':exact})
    return {'metrics':metrics,'total':len(rows),'exact':sum(d['exact'] for d in metrics.values()),'cases':details}
def batch(stories,rows,rng):
    data=[]
    # Equal number of story and instruction examples, with separately normalized losses.
    for _ in range(4):
        s=rng.choice(stories);i=rng.randrange(max(1,len(s)-96));a=list(s[i:i+97]);a+=[tc.PAD]*(97-len(a));data.append((a[:-1],a[1:]))
    data.extend(rng.choice(rows) for _ in range(4))
    return torch.tensor([x for x,y in data]),torch.tensor([y for x,y in data])
def train(m,o,docs,rows,rng,steps):
    m.train();sl=il=0.;st=it=0
    for i in range(steps):
        x,y=batch(docs,rows,rng);o.zero_grad(set_to_none=True);z=m(x)
        a=F.cross_entropy(z[:4].reshape(-1,1028),y[:4].reshape(-1),ignore_index=tc.PAD)
        b=F.cross_entropy(z[4:].reshape(-1,1028),y[4:].reshape(-1),ignore_index=tc.PAD)
        loss=.45*a+.55*b;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        sl+=float(a.detach());il+=float(b.detach());st+=int((y[:4]!=tc.PAD).sum());it+=int((y[4:]!=tc.PAD).sum())
    return {'updates':steps,'story_targets':st,'response_targets':it,'mean_story_loss':sl/steps,'mean_response_loss':il/steps}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(1515);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'control1028-step60640.pt');assert start==60640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'control1028-fp32.safetensors')))
    rc.verify_quant(m,a.parent/'control1028-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    stories,manifest=load_corpus(a.prefix,a.extension,a.ledger,tok)
    authored=json.loads((ROOT/'foundation14/independent-cases.json').read_text())['cases'];train_lex,test_lex=vocabulary(stories,tok,authored)
    training=dataset(tok,train_lex);test=dataset(tok,test_lex,True);shared=dataset(tok,train_lex,True,True)
    train_keys={norm(x['prompt']) for x in training};shared=[x for x in shared if norm(x['prompt']) not in train_keys]
    assert not {norm(x['prompt']) for x in training}&{norm(x['prompt']) for x in test+authored+diag.cases()}
    # A fixed heldout subset keeps evaluation inexpensive, stratified by task family.
    rng=random.Random(15015);held=[]
    for k in ('copy','position','mapping','before'):
        group=[x for x in test if x['kind']==k];held.extend(rng.sample(group,min(24,len(group))))
    rows=make_rows(tok,training);assert len(rows)==len(training)
    assert len(shared)>=40
    (a.out/'instruction-shared-vocab-heldout.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in shared))
    (a.out/'instruction-train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in training))
    (a.out/'instruction-heldout.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in held))
    sets=rc.validation(a.out.parent/'sft-valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    base=rc.evaluate(m,sets);base_held=assess(m,tok,held);base_auth=assess(m,tok,authored);base_shared=assess(m,tok,shared)
    stages=[]
    for stage,lr in enumerate((.0003,.0002,.0001),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,stories,rows,r,4000);step=start+stage*4000
        cp=a.out/f'instruction-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        # Selection uses story validation and training objective, not heldout answers.
        ev=tc.evaluate(m,*sets[1])
        stages.append({'checkpoint':cp.name,'step':step,'training':tr,'selection_story':ev})
        print('INSTRUCTION_STAGE',json.dumps(stages[-1]),flush=True)
    # Report final fixed schedule rather than cherry-picking on the test.
    best=a.out/stages[-1]['checkpoint']
    m,o,r,step=tc.load_checkpoint(best)
    final=rc.evaluate(m,sets);final_held=assess(m,tok,held);final_auth=assess(m,tok,authored);final_shared=assess(m,tok,shared)
    x,xo,xr,_=tc.load_checkpoint(best);y,yo,yr,_=tc.load_checkpoint(best)
    train(x,xo,stories,rows,xr,8);train(y,yo,stories,rows,yr,4)
    temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);train(y,yo,stories,rows,yr,4);temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'instruction-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'instruction-int8.safetensors');rc.verify_quant(m,a.out/'instruction-int8.safetensors')
    quant=rc.evaluate(qm,sets);quant_held=assess(qm,tok,held);quant_auth=assess(qm,tok,authored);quant_shared=assess(qm,tok,shared)
    report={'scope':'original synthetic response-only instruction experiment with story replay; independent lineage','parent_step':start,'actual_updates':12000,'selected_step':step,'selected_checkpoint':best.name,'corpus':manifest,'instruction_train_examples':len(training),'instruction_test_examples':len(held),'stages':stages,'baseline_story':base,'final_story':final,'int8_story':quant,'baseline_heldout':base_held,'final_heldout':final_held,'int8_heldout':quant_held,'baseline_authored':base_auth,'final_authored':final_auth,'int8_authored':quant_auth,'baseline_shared':base_shared,'final_shared':final_shared,'int8_shared':quant_shared,'lexical_pool':{'train':len(train_lex),'heldout':len(test_lex)},'recovery_bit_exact':True,'promotion':'blocked','historical_continuation_admitted_tokens':0}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'ATTRIBUTION.txt').write_text('Original procedurally authored instruction examples for ChatOTL research. No third-party instruction dataset or benchmark answers used in training. Story replay uses TinyStories CDLA-Sharing-1.0; see upstream corpus manifests.\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('INSTRUCTION_RESULT',json.dumps({k:report[k] for k in ('parent_step','actual_updates','selected_step','instruction_train_examples','instruction_test_examples','baseline_story','final_story','int8_story','recovery_bit_exact')}|{k:{'total':report[k]['total'],'exact':report[k]['exact'],'metrics':report[k]['metrics']} for k in ('baseline_heldout','final_heldout','int8_heldout','baseline_authored','final_authored','int8_authored','baseline_shared','final_shared','int8_shared')}),flush=True)
if __name__=='__main__':main()
