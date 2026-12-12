"""Original synthetic instruction control with held-out lexical/template groups.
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
def dataset(test=False):
    # Entire vocabulary and wording families split between train and test.
    words=(['pebble','acorn','button','shell','feather','stone','leaf','coin'] if test else ['plum','drum','sock','lamp','rope','fork','brick','comb','brush','plate','tent','wheel','plank','bead','flag','pear'])
    colors=(['violet','amber','silver','gold'] if test else ['pink','black','white','brown','orange','purple'])
    names=(['Jude','Wren','Seth','Faye'] if test else ['Gus','Zane','Kit','Pip','Luz','Drew','June','Cleo'])
    out=[]
    def add(kind,prompt,answer):
        out.append({'kind':kind,'prompt':prompt,'answer':answer})
    for a in words:
        add('copy',f'Please output just this word: {a}\nAnswer:' if test else f'Copy the word {a} and nothing else.\nAnswer:',a)
        add('copy',f'Your response should contain only {a}.\nAnswer:' if test else f'Say {a} without any other words.\nAnswer:',a)
        for b in words:
            if a==b:continue
            add('position',f'Give the last word from "{a} {b}".\nAnswer:' if test else f'Which is the second word in "{a} {b}"? Reply with it.\nAnswer:',b)
            add('position',f'Give the opening word from "{a} {b}".\nAnswer:' if test else f'Choose word number one: {a} {b}.\nAnswer:',a)
        for c in colors:
            add('attribute',f'A {a} looks {c}. State its shade.\nAnswer:' if test else f'The {a} is {c}. Name its color only.\nAnswer:',c)
    for i,a in enumerate(names):
        for j,b in enumerate(names):
            if i==j:continue
            for k,w in enumerate(words):
                v=words[(k+1)%len(words)]
                add('relation',f'{a} took a {w}; {b} took a {v}. Name the person with the {w}.\nAnswer:' if test else f'{a} has a {w}. {b} has a {v}. Who has the {w}? Give their name.\nAnswer:',a)
    assert len({norm(r['prompt']) for r in out})==len(out)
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
        loss=.65*a+.35*b;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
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
    training=dataset();test=dataset(True);authored=json.loads((ROOT/'foundation14/independent-cases.json').read_text())['cases']
    assert not {norm(x['prompt']) for x in training}&{norm(x['prompt']) for x in test+authored+diag.cases()}
    # A fixed heldout subset keeps evaluation inexpensive, stratified by task family.
    rng=random.Random(15015);held=[]
    for k in ('copy','position','attribute','relation'):
        group=[x for x in test if x['kind']==k];held.extend(rng.sample(group,min(24,len(group))))
    rows=make_rows(tok,training);assert len(rows)==len(training)
    (a.out/'instruction-train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in training))
    (a.out/'instruction-heldout.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in held))
    sets=rc.validation(a.out.parent/'sft-valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    base=rc.evaluate(m,sets);base_held=assess(m,tok,held);base_auth=assess(m,tok,authored)
    stages=[]
    for stage,lr in enumerate((.0003,.00015,.00008),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,stories,rows,r,800);step=start+stage*800
        cp=a.out/f'instruction-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        # Selection uses story validation and training objective, not heldout answers.
        ev=tc.evaluate(m,*sets[1])
        stages.append({'checkpoint':cp.name,'step':step,'training':tr,'selection_story':ev})
        print('INSTRUCTION_STAGE',json.dumps(stages[-1]),flush=True)
    # Report final fixed schedule rather than cherry-picking on the test.
    best=a.out/stages[-1]['checkpoint']
    m,o,r,step=tc.load_checkpoint(best)
    final=rc.evaluate(m,sets);final_held=assess(m,tok,held);final_auth=assess(m,tok,authored)
    x,xo,xr,_=tc.load_checkpoint(best);y,yo,yr,_=tc.load_checkpoint(best)
    train(x,xo,stories,rows,xr,8);train(y,yo,stories,rows,yr,4)
    temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);train(y,yo,stories,rows,yr,4);temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'instruction-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'instruction-int8.safetensors');rc.verify_quant(m,a.out/'instruction-int8.safetensors')
    quant=rc.evaluate(qm,sets);quant_held=assess(qm,tok,held);quant_auth=assess(qm,tok,authored)
    report={'scope':'original synthetic response-only instruction experiment with story replay; independent lineage','parent_step':start,'actual_updates':2400,'selected_step':step,'selected_checkpoint':best.name,'corpus':manifest,'instruction_train_examples':len(training),'instruction_test_examples':len(held),'stages':stages,'baseline_story':base,'final_story':final,'int8_story':quant,'baseline_heldout':base_held,'final_heldout':final_held,'int8_heldout':quant_held,'baseline_authored':base_auth,'final_authored':final_auth,'int8_authored':quant_auth,'recovery_bit_exact':True,'promotion':'blocked','historical_continuation_admitted_tokens':0}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'ATTRIBUTION.txt').write_text('Original procedurally authored instruction examples for ChatOTL research. No third-party instruction dataset or benchmark answers used in training. Story replay uses TinyStories CDLA-Sharing-1.0; see upstream corpus manifests.\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('INSTRUCTION_RESULT',json.dumps({k:report[k] for k in ('parent_step','actual_updates','selected_step','instruction_train_examples','instruction_test_examples','baseline_story','final_story','int8_story','recovery_bit_exact')}|{k:{'total':report[k]['total'],'exact':report[k]['exact'],'metrics':report[k]['metrics']} for k in ('baseline_heldout','final_heldout','int8_heldout','baseline_authored','final_authored','int8_authored')}),flush=True)
if __name__=='__main__':main()
