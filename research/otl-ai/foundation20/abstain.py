"""Calibrated learned span abstention. Matched answerable/unanswerable fixtures.
Unanswerable means the stated evidence cannot supply the requested entity,
not that the answer does not exist in the world. Frozen causal LM preserved."""
import argparse,json,pathlib,random,sys
import torch
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation19'))
import span as p
from fresh20 import fresh
rc=p.rc;tc=p.tc;t=p.t
def pairs(n,seed,held=False):
    rng=random.Random(seed);out=[];seen=set()
    names=['Nora','Felix','Hazel','Mina','Ruth','Milo','Iris','Jules'] if held else ['Sam','Tom','Lily','Ben','Jack','Anna','Lucy','Ella','Max','Sara','Jim','May','Tim','Rose','Kate','Leo']
    items=['lantern','ribbon','shell','brush','bell','basket','scarf','ruler'] if held else ['book','ball','coin','cup','key','hat','spoon','pencil','apple','shoe','toy','box','bag','pen','stone','flower']
    locations=['attic','porch','cellar','barn','shed','hall'] if held else ['garden','house','school','shop','room','park','kitchen','yard','bedroom','table','shelf','door']
    while len(out)<2*n:
        a,b,c=rng.sample(names,3);u,v=rng.sample(items,2);l,m=rng.sample(locations,2)
        if len(out)%4==0:
            passage=f'{a} put the {u} in the {l}. {b} put the {v} in the {m}.'
            q=lambda name:f'Identify the object left by {name}.' if held else f'What did {name} put away?'
            answer=u
        else:
            passage=f'{a} carried the {u} to the {l}. {b} carried the {v} to the {m}.'
            q=lambda name:f'What destination did {name} reach?' if held else f'Where did {name} go?'
            answer=l
        prompt=lambda name:f'Passage: {passage}\nQuestion: {q(name)}\nAnswer:'
        x,y=prompt(a),prompt(c)
        if x in seen or y in seen:continue
        seen.update((x,y));out.extend([{'kind':'answerable','prompt':x,'answer':answer},{'kind':'unanswerable','prompt':y,'answer':''}])
    return out
def encode(tok,r):
    if r['answer']:return p.encode(tok,r)
    x=[tc.BOS]+tok.encode(r['prompt'])+[tc.SEP]
    if len(x)>96:return None
    return x+[tc.PAD]*(96-len(x)),[(0,0)]
@torch.no_grad()
def evaluate(m,tok,rows):
    m.eval();out=[]
    for r in rows:
        z=encode(tok,r);assert z is not None
        ids,labels=z;logits=m.spans(torch.tensor([ids])).flatten();pr=logits.softmax(0)
        nonnull=logits.clone();nonnull[0]=-torch.inf;j=int(nonnull.argmax());a,b=divmod(j,96)
        pred=tok.decode(ids[a:b+1]).strip()
        out.append({**r,'best_nonnull':pred,'null_probability':float(pr[0]),'margin':float(logits[0]-logits[j])})
    return out
def metrics(rows,threshold):
    ans=[r for r in rows if r['answer']];null=[r for r in rows if not r['answer']]
    kept=[r for r in rows if r['margin']<threshold]
    correct=sum(r['best_nonnull']==r['answer'] for r in kept)
    return {'answerable':len(ans),'unanswerable':len(null),'exact_answerable':sum(r['margin']<threshold and r['best_nonnull']==r['answer'] for r in ans),'correct_abstentions':sum(r['margin']>=threshold for r in null),'false_abstentions':sum(r['margin']>=threshold for r in ans),'coverage':len(kept)/len(rows),'selective_accuracy':correct/max(1,len(kept)),'threshold':threshold}
def main():
    a=argparse.ArgumentParser()
    for k in ('parent','out','source'):a.add_argument(k,type=pathlib.Path)
    a=a.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(200055);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=p.Span
    for root in (a.parent,a.source):
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/'span-step138640.pt');assert start==138640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'span-fp32.safetensors')));rc.verify_quant(m,a.parent/'span-int8.safetensors');p.freeze(m)
    frozen={n:v.detach().clone() for n,v in m.named_parameters() if not v.requires_grad}
    moments={n:{k:v.clone() if torch.is_tensor(v) else v for k,v in o.state[p].items()} for n,p in m.named_parameters() if n in frozen}
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    prior=t.read_jsonl(a.parent/'instruction-train.jsonl');source=t.read_jsonl(a.source/'source-heldout.jsonl')
    cal=pairs(128,200057,True);test=pairs(256,200058,True)
    calkeys={x['prompt'] for x in cal};test=[x for x in test if x['prompt'] not in calkeys]
    assert sum(bool(x['answer']) for x in test)>=200 and sum(not x['answer'] for x in test)>=200
    blocked={t.norm(x['prompt']) for x in cal+test+source};new=pairs(12000,200056)
    rows=[];training=[];seen=set()
    for x in prior+new:
        k=t.norm(x['prompt'])
        if k in blocked or k in seen:continue
        z=encode(tok,x)
        if not z:continue
        if x['answer'] and z[1]==[(0,0)]:continue
        rows.append(z);training.append(x);seen.add(k)
    assert sum(z[1]==[(0,0)] for z in rows)>=11000
    fset,meta=fresh(a.out.parent/'fresh',tok);base=tc.evaluate(m,*fset)
    baseline=metrics(evaluate(m,tok,test),0);basesource=p.assess(m,tok,source)
    stages=[]
    for i,lr in enumerate((.0003,.00015,.00008),1):
        for g in o.param_groups:g['lr']=lr
        tr=p.train(m,o,rows,r,1000);step=start+1000*i;cp=a.out/f'span-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for n,v in m.named_parameters():
        if n in frozen:assert torch.equal(v,frozen[n]) and tc.state_equal(o.state[v],moments[n])
    assert tc.evaluate(m,*fset)==base
    calrows=evaluate(m,tok,cal);thresholds=[-5,-3,-2,-1,0,1,2,3,5]
    best=max((metrics(calrows,x) for x in thresholds),key=lambda d:d['exact_answerable']/d['answerable']+d['correct_abstentions']/d['unanswerable'])
    testrows=evaluate(m,tok,test);final=metrics(testrows,best['threshold']);finalsource=p.assess(m,tok,source)
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);p.freeze(x);p.freeze(y)
    p.train(x,xo,rows,xr,8);p.train(y,yo,rows,yr,4);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);p.freeze(y);p.train(y,yo,rows,yr,4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'span-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'span-int8.safetensors');rc.verify_quant(m,a.out/'span-int8.safetensors')
    report={'scope':'extractive span abstention; matched synthetic fixture test, not open-domain calibration','parent_step':start,'selected_step':step,'updates':3000,'training_examples':len(rows),'null_training_examples':sum(z[1]==[(0,0)] for z in rows),'stages':stages,'fresh_holdout':meta,'baseline_fresh':base,'final_fresh':base,'baseline_test':baseline,'calibration':best,'test':final,'int8_test':metrics(evaluate(qm,tok,test),best['threshold']),'baseline_source':basesource,'final_source':finalsource,'int8_source':p.assess(qm,tok,source),'test_cases':testrows,'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'instruction-train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in training))
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':96,'layers':8,'width':96,'ff':768,'head':'span','null_margin_threshold':best['threshold']},indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F20_ABSTAIN_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','test_cases','baseline_source','final_source','int8_source')}|{k:report[k]['exact'] for k in ('baseline_source','final_source','int8_source')}),flush=True)
if __name__=='__main__':main()
