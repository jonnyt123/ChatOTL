"""Held-out narrative conditioning: score identical continuations with true vs
length-matched unrelated context. Pair contexts by token length, not answer
labels. All stories from the disjoint Foundation18 official validation split.
This measures continuation sensitivity, not human-rated coherence.
"""
import argparse,json,pathlib,sys,random,math
import torch
from safetensors.torch import load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation17'))
import memory,train as prior_train
from fresh18 import fresh
rc=memory.rc;tc=rc.tc
@torch.no_grad()
def score(m,prefix,tail):
    # Identical target tokens, one teacher-forced conditional probability each.
    ids=prefix+tail;x=torch.tensor([ids[:-1]])
    y=torch.tensor(tail);z=m(x)[0,len(prefix)-1:]
    return float(torch.nn.functional.cross_entropy(z,y,reduction='sum'))
def cases(docs):
    eligible=[(i,list(s)) for i,s in enumerate(docs) if len(s)>224]
    chosen=random.Random(180071).sample(eligible,256)
    out=[]
    for i in range(128):
        ai,a=chosen[i];bi,b=chosen[i+128]
        # Exactly the same 32-token continuation for positive and negative.
        # Evaluate final 32 targets while keeping total input inside each capacity.
        out.append((ai,bi,a[1:193],b[1:193],a[193:225]))
    return out
def assess(m,rows,length):
    m.eval();details=[]
    for ai,bi,a,b,tail in rows:
        p=length-31
        good=score(m,a[-p:],tail);bad=score(m,b[-p:],tail)
        details.append({'positive_index':ai,'negative_index':bi,'targets':len(tail),'true_nll':good,'unrelated_nll':bad,'correct':good<bad})
    n=sum(x['targets'] for x in details);good=sum(x['true_nll'] for x in details);bad=sum(x['unrelated_nll'] for x in details)
    return {'context':length,'pairs':len(details),'correct':sum(x['correct'] for x in details),'targets':n,'true_perplexity':math.exp(good/n),'unrelated_perplexity':math.exp(bad/n),'nll_gap_per_target':(bad-good)/n,'cases':details}
def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(180071);torch.use_deterministic_algorithms(True)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    fset,meta=fresh(a.out.parent/'fresh',tok);rows=cases(fset[0]);results={}
    specs=[('small',prior_train.Base,96,276640,'model'),('wide',prior_train.Wide,96,132640,'model'),('deep12',prior_train.Deep12,96,102640,'model'),('memory',memory.Memory192,192,234640,'memory')]
    for name,cls,ctx,step,stem in specs:
        root=a.inputs/f'{name}-output'
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
        tc.Model=cls;tc.CONTEXT=ctx;m,o,r,s=tc.load_checkpoint(root/f'{stem}-step{step}.pt');assert s==step
        assert tc.state_equal(m.state_dict(),load_file(str(root/f'{stem}-fp32.safetensors')))
        qm=rc.verify_quant(m,root/f'{stem}-int8.safetensors')
        results[name]={str(c):assess(m,rows,c) for c in (96,192) if c<=ctx}
        results[name]['int8']={str(c):assess(qm,rows,c) for c in (96,192) if c<=ctx}
        print('NARRATIVE_RESULT',name,json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='cases'} for k,v in results[name].items() if k!='int8'}),flush=True)
    report={'scope':'same continuation targets with true vs unrelated preceding text; not a human coherence rating','holdout':meta,'pairs':[{'true_id':fset[1][ai]['id'],'unrelated_id':fset[1][bi]['id']} for ai,bi,*_ in rows],'results':results,'promotion':'blocked'}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(rc.digest(a.out/'benchmark.json')+'  benchmark.json\n')
if __name__=='__main__':main()
