"""Independent narrative corruption and response confidence diagnostics on retained controls."""
import json,math,pathlib,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from train30 import Wide,Deep12,rc,tc,ROOT
from fresh30 import fresh
from facts_grounded30 import fixtures,composed,p,t
sys.path.insert(0,str(ROOT/'foundation20'))
from scale import WideFF as Expanded
def load(root,path,stem,step,cls):
    d=root/path
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(d/n)==h
    tc.CONTEXT=96;tc.Model=cls;m,o,r,s=tc.load_checkpoint(d/f'{stem}-step{step}.pt');assert s==step
    assert tc.state_equal(m.state_dict(),load_file(str(d/f'{stem}-fp32.safetensors')));m.eval();return m
@torch.no_grad()
def narrative(m,docs):
    rows=[list(s[1:97]) for s in docs if len(s)>=97][:256];assert len(rows)==256
    a=torch.tensor(rows);wrong_order=torch.cat((a[:,24:48],a[:,:24],a[:,48:]),1)
    other=torch.cat((a.roll(1,0)[:,:48],a[:,48:]),1)
    def score(x):
        parts=[]
        for i in range(0,len(x),16):
            z=x[i:i+16];log=m(z[:,:-1])[:,71:].log_softmax(-1)
            parts.append(log.gather(2,z[:,72:,None]).squeeze(-1).sum(1))
        return torch.cat(parts)
    true=score(a);order=score(wrong_order);distract=score(other)
    return {'stories':len(rows),'targets_per_story':24,'order_correct':int((true>order).sum()),'unrelated_prefix_correct':int((true>distract).sum()),'both_correct':int(((true>order)&(true>distract)).sum()),'order_mean_margin':float((true-order).mean()),'unrelated_mean_margin':float((true-distract).mean()),'ties_order':int((true==order).sum()),'ties_unrelated':int((true==distract).sum())}
@torch.no_grad()
def confidence(m,tok,rows):
    cases=[]
    for row in rows:
        ids=p.prompt(tok,row['prompt'])
        if ids is None:continue
        x=torch.tensor([ids]);z,v,h=m.encode_prompt(x);ys=[tc.BOS];out=[];logp=0;stop=False
        for _ in range(p.MAX):
            raw=m.decode(x,z,v,h,torch.tensor([ys]))[0,-1]
            masked=raw.clone();masked[[tc.PAD,tc.BOS,tc.SEP]]=-torch.inf
            k=int(masked.argmax());logp+=float(raw[k])
            if k==tc.EOS:stop=True;break
            out.append(k);ys.append(k)
        pred=tok.decode(out).strip();c=math.exp(min(0,logp)) if stop else 0.
        cases.append({**row,'prediction':pred,'exact':pred==row['answer'],'eos':stop,'sequence_confidence':c})
    assert cases and len(cases)%2==0
    n=len(cases);bins=[]
    for i in range(10):
        lo=i/10;hi=(i+1)/10
        rr=[x for x in cases if lo<=x['sequence_confidence'] and (x['sequence_confidence']<hi or i==9)]
        if rr:bins.append({'n':len(rr),'confidence':sum(x['sequence_confidence'] for x in rr)/len(rr),'accuracy':sum(x['exact'] for x in rr)/len(rr)})
    thresholds={}
    for threshold in (0,.1,.25,.5,.75,.9):
        rr=[x for x in cases if x['sequence_confidence']>=threshold]
        thresholds[str(threshold)]={'coverage':len(rr)/n,'exact_accuracy':sum(x['exact'] for x in rr)/len(rr) if rr else None}
    return {'total':n,'exact':sum(x['exact'] for x in cases),'both_correct_pairs':sum(cases[i]['exact'] and cases[i+1]['exact'] for i in range(0,n,2)),'ece':sum(b['n']/n*abs(b['confidence']-b['accuracy']) for b in bins),'brier':sum((x['sequence_confidence']-int(x['exact']))**2 for x in cases)/n,'bins':bins,'thresholds':thresholds,'cases':cases}
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(300099)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA));fset,meta=fresh(out.parent/'fresh',tok)
    models=[('wide','foundation29/wide-output','model',300640,Wide),('scale','foundation29/scale-output','wideff',210640,Expanded),('deep','foundation29/deep-output','model',276640,Deep12),('ending-control','foundation27/ending-output','model',264640,Wide)]
    narr={name:narrative(load(root,path,stem,step,cls),fset[0]) for name,path,stem,step,cls in models}
    rows=[];used=set()
    for group in (fixtures(256,300098,True),composed(512,300099,True)):
        for i in range(0,len(group),2):
            pair=group[i:i+2];keys={t.norm(v['prompt']) for v in pair}
            if len(keys)!=2 or keys&used or any(p.encode(tok,v) is None for v in pair):continue
            used.update(keys);rows.extend(pair)
            if len(rows)>=512:break
        if len(rows)>=512:break
    # Exclude exact prompts from every retained training and evaluation source.
    # The independent seed is not alone sufficient to guarantee disjointness.
    blocked=set()
    for path in ('foundation22/response-output','foundation29/paired-output','foundation29/human-output'):
        d=root/path
        for fname in ('training.jsonl','new-training.jsonl','human-train.jsonl','human-test.jsonl'):
            f=d/fname
            if f.exists():blocked.update(t.norm(v['prompt']) for v in t.read_jsonl(f))
        j=json.loads((d/'benchmark.json').read_text())
        for v in j.get('tests',j.get('legacy_final',{})).values():
            blocked.update(t.norm(x['prompt']) for x in v.get('cases',[]))
    rows=[v for i in range(0,len(rows),2) if not any(t.norm(q['prompt']) in blocked for q in rows[i:i+2]) for v in rows[i:i+2]]
    assert len(rows)>=128
    response={}
    for name,path,step in (('parent','foundation22/response-output',150640),('paired','foundation29/paired-output',162640),('human','foundation29/human-output',156640)):
        m=load(root,path,'response',step,p.Response);response[name]=confidence(m,tok,rows)
    report={'narrative':narr,'response_confidence':response,'fresh_holdout':meta,'scope':'held-out natural-story token order corruption; exact-match sequence probability reliability diagnostic on disjoint synthetic prompts; not human-rated coherence or calibrated deployment','promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F30_QUALITY_RESULT',json.dumps({'narrative':narr,'response':{k:{a:b for a,b in v.items() if a!='cases'} for k,v in response.items()}}),flush=True)
if __name__=='__main__':main()
