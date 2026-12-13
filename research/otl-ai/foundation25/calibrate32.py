"""Held-out response reliability and constrained EOS operating-point evaluation.
No base tensor updates; pair groups never split across calibration/evaluation.
"""
import hashlib,json,math,pathlib,random,sys
import torch
from torch.nn import functional as F
from eos31 import load,features,metrics,Wide,rc,tc,ROOT
from fresh31 import fresh
def wilson(success,n,z=1.96):
    if not n:return 0.
    p=success/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
def response_fit(cases):
    assert len(cases)%2==0
    order=list(range(len(cases)//2));random.Random(320071).shuffle(order)
    n=len(order)//2
    fit=[cases[2*i+j] for i in order[:n] for j in (0,1)]
    held=[cases[2*i+j] for i in order[n:] for j in (0,1)]
    assert not {x['prompt'] for x in fit}&{x['prompt'] for x in held}
    def data(rows):
        p=torch.tensor([x['sequence_confidence'] for x in rows],dtype=torch.float64).clamp(1e-6,1-1e-6)
        return p.logit(),torch.tensor([x['exact'] for x in rows],dtype=torch.float64)
    x,y=data(fit);a,b=data(held)
    w=torch.nn.Parameter(torch.tensor([1.,0.],dtype=torch.float64))
    opt=torch.optim.LBFGS([w],max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(w[0]*x+w[1],y)+.001*(w[0]-1).square()
        loss.backward();return loss
    opt.step(closure)
    with torch.no_grad():
        p=(w[0]*x+w[1]).sigmoid();q=(w[0]*a+w[1]).sigmoid()
        candidates=[]
        for threshold in sorted(set(p.tolist())):
            mask=p>=threshold;count=int(mask.sum());correct=int(y[mask].sum())
            if count>=20 and wilson(correct,count)>=.8:
                candidates.append((count,threshold))
        # A failed coverage gate produces explicit abstention, not a fabricated accuracy.
        threshold=max(candidates)[1] if candidates else None
        def stats(pred,target):
            brier=float((pred-target).square().mean());ece=0.
            for i in range(10):
                mask=(pred>=i/10)&((pred<(i+1)/10) if i<9 else (pred<=1))
                if mask.any():ece+=float(mask.double().mean()*abs(pred[mask].mean()-target[mask].mean()))
            return {'brier':brier,'ece':ece,'nll':float(F.binary_cross_entropy(pred.clamp(1e-9,1-1e-9),target))}
        mask=q>=threshold if threshold is not None else torch.zeros_like(q,dtype=torch.bool)
        count=int(mask.sum());correct=int(b[mask].sum())
        return {'fit_cases':len(fit),'heldout_cases':len(held),'coefficients':w.tolist(),'raw':stats(a.sigmoid(),b),'calibrated':stats(q,b),'threshold_selected_on_fit_only':threshold,'fit_gate_target_wilson_lower':.8,'heldout_accepted':count,'heldout_correct':correct,'heldout_accuracy':correct/count if count else None,'heldout_wilson_lower':wilson(correct,count),'heldout_coverage':count/len(held),'promotion':'blocked'}
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(320073);tc.CONTEXT=96;tc.Model=Wide
    d=root/'foundation30/quality-output'
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(d/n)==h
    quality=json.loads((d/'benchmark.json').read_text())
    response={k:response_fit(v['cases']) for k,v in quality['response_confidence'].items()}
    wide=load(root/'foundation30/wide-output',324640);ending=load(root/'foundation27/ending-output',264640)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(out.parent/'valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    fset,meta=fresh(out.parent/'fresh',tok)
    x,y=features((wide,ending),sets[1][0],320091);z,v=features((wide,ending),fset[0],320092)
    w=torch.nn.Parameter(torch.tensor([.5,.5,0.]));opt=torch.optim.LBFGS([w],lr=.5,max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(x@w[:2]+w[2],y)+.001*w[:2].square().sum();loss.backward();return loss
    opt.step(closure)
    with torch.no_grad():
        a=x@w[:2]+w[2];b=z@w[:2]+w[2]
        # Choose bias on selection only, under the original ending control's false-positive budget.
        budget=int(((x[:,1]>0)&(y==0)).sum())
        neg=a[y==0].sort(descending=True).values
        cutoff=max(0.,float(neg[min(budget,len(neg)-1)]))
        report={'response':response,'eos':{'coefficients':w.tolist(),'selection_false_positive_budget':budget,'selection_logit_cutoff':cutoff,'selection':{'ending':metrics(x[:,1],y),'constrained':metrics(a-cutoff,y)},'heldout':{'ending':metrics(z[:,1],v),'unconstrained':metrics(b,v),'constrained':metrics(b-cutoff,v)}},'scope':'retrospective pair-disjoint split of previously reported response benchmark; EOS selection and repeated prior fresh pool with new window seeds; no independent final promotion set','fresh_holdout':meta,'promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F32_CALIBRATION_RESULT',json.dumps({k:v for k,v in report.items() if k!='fresh_holdout'}),flush=True)
if __name__=='__main__':main()
