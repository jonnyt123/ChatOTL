"""Independent EOS calibration: preserve every non-EOS relative logit and parent tensor."""
import json,math,pathlib,random,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from train31 import Wide,rc,tc,ROOT
from fresh31 import fresh
def load(root,step):
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    m,o,r,s=tc.load_checkpoint(root/f'model-step{step}.pt');assert s==step
    assert tc.state_equal(m.state_dict(),load_file(str(root/'model-fp32.safetensors')));m.eval();return m
@torch.no_grad()
def features(models,docs,seed):
    r=random.Random(seed);x=[];y=[];groups=[]
    for s in docs:
        if len(s)<194:continue
        assert s[-1]==tc.EOS
        x.append(list(s[-97:-1]));y.append(1)
        # Hard negatives near the end as well as ordinary nonterminal positions.
        ends=[r.randrange(96,len(s)-1) for _ in range(6)]
        ends+=[r.randrange(max(96,len(s)-64),len(s)-1) for _ in range(2)]
        for k in ends:x.append(list(s[k-96:k]));y.append(0)
        groups.append(len(y)//9-1)
    assert len(groups)>=200
    data=[]
    for i in range(0,len(x),32):
        batch=torch.tensor(x[i:i+32]);cols=[]
        for m in models:
            z=m(batch)[:,-1];non=torch.cat((z[:,:tc.EOS],z[:,tc.EOS+1:]),1)
            cols.append(z[:,tc.EOS]-non.logsumexp(-1))
        data.append(torch.stack(cols,1))
    return torch.cat(data),torch.tensor(y,dtype=torch.float32)
def metrics(logit,y):
    p=logit.sigmoid();pos=p[y==1];neg=p[y==0];bins=[]
    for i in range(10):
        mask=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1))
        if mask.any():bins.append((int(mask.sum()),float(p[mask].mean()),float(y[mask].mean())))
    return {'positive_cases':len(pos),'negative_cases':len(neg),'mean_true_eos':float(pos.mean()),'mean_internal_eos':float(neg.mean()),'internal_above_half':int((neg>.5).sum()),'true_above_half':int((pos>.5).sum()),'binary_nll':float(F.binary_cross_entropy_with_logits(logit,y)),'brier':float(((p-y)**2).mean()),'ece':sum(n*abs(c-a)/len(y) for n,c,a in bins)}
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(310093);tc.CONTEXT=96;tc.Model=Wide
    wide=load(root/'foundation30/wide-output',324640);ending=load(root/'foundation27/ending-output',264640)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(out.parent/'valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    fset,meta=fresh(out.parent/'fresh',tok)
    x,y=features((wide,ending),sets[1][0],310091);z,v=features((wide,ending),fset[0],310092)
    # Optimize on selection only. Fit a scalar EOS correction; relative non-EOS probabilities remain unchanged.
    w=torch.nn.Parameter(torch.tensor([.5,.5,0.]));opt=torch.optim.LBFGS([w],lr=.5,max_iter=100,line_search_fn='strong_wolfe')
    def predict(a):return a@w[:2]+w[2]
    def closure():
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(predict(x),y)+.001*w[:2].square().sum();loss.backward();return loss
    opt.step(closure)
    with torch.no_grad():
        report={'coefficients':w.tolist(),'training':{'wide':metrics(x[:,0],y),'ending':metrics(x[:,1],y),'calibrated':metrics(predict(x),y)},'heldout':{'wide':metrics(z[:,0],v),'ending':metrics(z[:,1],v),'calibrated':metrics(predict(z),v)},'fresh_holdout':meta,'scope':'two-model EOS log-odds calibration on 1 positive and 8 internal windows; no base tensor changes; not natural prevalence or production calibration','promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F31_EOS_RESULT',json.dumps({k:v for k,v in report.items() if k!='fresh_holdout'}),flush=True)
if __name__=='__main__':main()
