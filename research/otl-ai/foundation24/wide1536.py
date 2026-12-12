"""1536-token feasibility gate and frozen residual extension.
No concatenated documents. If evidence is insufficient, publish census and
broader 768-token evaluation without training a misleading long model."""
import argparse,copy,json,pathlib,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation23'))
import wide768 as p
from fresh24 import fresh
sys.path.insert(0,str(ROOT/'foundation19'))
from long_eval import long_pool
from corpus24 import load
from foundation24_eval import paired
tc=p.tc;rc=p.rc
class Memory1536(p.Memory768):
    def __init__(self,vocab):
        super().__init__(vocab)
        for k in ('q','k','v','out'):
            z=nn.Linear(96,96,bias=False)
            if k=='out':nn.init.zeros_(z.weight)
            else:z.apply(self.init)
            setattr(self,'extra_'+k,z)
    def forward(self,x):
        n=x.shape[1]
        if n<=768:return super().forward(x)
        assert n<=1536
        prefix=x[:,:-768];tail=x[:,-768:];base=super().forward(tail)
        h=self.hidden(tail[:,-96:]);states=torch.cat([self.hidden(prefix[:,i:i+96]) for i in range(0,prefix.shape[1],96)],dim=1)
        def heads(t):return t.reshape(t.shape[0],t.shape[1],4,24).transpose(1,2)
        z=F.scaled_dot_product_attention(heads(self.extra_q(h)),heads(self.extra_k(states)),heads(self.extra_v(states)))
        delta=F.linear(self.extra_out(z.transpose(1,2).contiguous().reshape(x.shape[0],96,96)),self.embed.weight)
        return torch.cat([F.linear(states,self.embed.weight),base[:,:-96],base[:,-96:]+delta],dim=1)
def freeze(m):
    for n,v in m.named_parameters():v.requires_grad_(n.startswith('extra_'))
def batch(docs,r):
    rows=[]
    for _ in range(2):
        s=r.choice(docs);i=r.randrange(len(s)-1536);rows.append(list(s[i:i+1537]))
    a=torch.tensor(rows);y=a[:,1:].clone();y[:,:-96]=tc.PAD
    return a[:,:-1],y
def main():
    a=argparse.ArgumentParser()
    for k in ('parent','prefix','out','extension','ledger','tail','longtail','newtail','tail22','tail23','tail24'):a.add_argument(k,type=pathlib.Path)
    a=a.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(191536);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    tc.CONTEXT=768;tc.Model=p.Memory768
    for l in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'memory-step211640.pt');assert start==211640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'memory-fp32.safetensors')))
    qold=rc.verify_quant(old,a.parent/'memory-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail,a.longtail,a.newtail,a.tail22,a.tail23,a.tail24)
    census={str(k):sum(len(s)>k for s in docs) for k in (384,768,1024,1536,2048,3072,4096)}
    maximum=max(map(len,docs));pool=[s for s in docs if len(s)>1536]
    fset,meta=fresh(a.out.parent/'fresh',tok)
    # Rare long validation stories have been previously used. Use the full pinned
    # validation file for a reused-population diagnostic, never select stages on it.
    from fresh19 import fresh as earlier
    _,_=earlier(a.out.parent/'long-prior',tok)
    longdocs,longmeta=long_pool(a.out.parent/'long-prior',tok,768,1024)
    very,verymeta=long_pool(a.out.parent/'long-prior',tok,1536,512)
    prior=paired(old,longdocs,(96,192,384,768));priorq=paired(qold,longdocs,(96,192,384,768))
    report={'corpus':manifest,'length_census':census,'maximum_document_tokens':maximum,'fresh_holdout':meta,'long_holdout':longmeta,'very_long_holdout':verymeta,'long_evaluation_scope':'reused earlier official long-document population; four matched targets per story','verified_parent_768':prior,'parent_int8_768':priorq,'updates':0,'promotion':'blocked','historical_admission':0}
    # Predeclared minimum; even if it passes, experimental only.
    if len(pool)>=256 and len(very)>=32:
        tc.CONTEXT=1536;m=Memory1536(old.vocab);o=tc.optimizer(m)
        with torch.no_grad():
            d=dict(m.named_parameters())
            for k,v in old.named_parameters():d[k].copy_(v);o.state[d[k]]=copy.deepcopy(oo.state[v])
            for g,h in zip(o.param_groups,oo.param_groups):
                for k,v in h.items():
                    if k!='params':g[k]=copy.deepcopy(v)
        freeze(m);old.eval();m.eval()
        g=torch.Generator().manual_seed(191536)
        for n in (96,192,384,768):
            x=torch.randint(0,1028,(2,n),generator=g);assert torch.equal(old(x),m(x))
        x=torch.randint(0,1028,(2,1536),generator=g);assert torch.equal(old(x[:,-768:])[:,-96:],m(x)[:,-96:])
        y=x.clone();y[:,-16:]=0;assert torch.allclose(m(x)[:,:-16],m(y)[:,:-16],atol=1e-5,rtol=0)
        tc.Model=Memory1536;tc.batch=batch
        # Fixed schedule, no selection on fresh holdout.
        stages=[]
        for i,lr in enumerate((.0004,.0002,.0001),1):
            for group in o.param_groups:group['lr']=lr
            tr=tc.train(m,o,pool,r,1000,'memory1536');step=start+i*1000
            cp=a.out/f'memory-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
        d=dict(m.named_parameters())
        for k,v in old.named_parameters():assert torch.equal(v,d[k]) and tc.state_equal(oo.state[v],o.state[d[k]])
        m.eval();assert paired(m,longdocs,(96,192,384,768))==prior
        x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
        tc.train(x,xo,pool,xr,8,'uninterrupted');tc.train(y,yo,pool,yr,4,'interrupted-a')
        tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);tc.train(y,yo,pool,yr,4,'interrupted-b');tmp.unlink()
        assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
        save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'memory-fp32.safetensors'))
        qm=tc.quantize(m,a.out/'memory-int8.safetensors');rc.verify_quant(m,a.out/'memory-int8.safetensors')
        report.update({'updates':3000,'selected_step':step,'stages':stages,'matched1536':paired(m,very,(192,384,768,1536)),'int8_matched1536':paired(qm,very,(192,384,768,1536)),'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'decision':'experimental extension trained'})
        (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':1536,'layers':8,'width':96,'ff':768,'memory_levels':[192,384,768,1536]},indent=2)+'\n')
    else:report['decision']='1536 training blocked by predeclared minimum 256 distinct train and 32 disjoint heldout documents'
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F24_WIDE1536_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','long_holdout','very_long_holdout')}),flush=True)
if __name__=='__main__':main()
