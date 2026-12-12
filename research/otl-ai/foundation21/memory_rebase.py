"""Long-context continuation with complete long-tail corpus and new 2048 residual.
Improved Foundation20 1536 path is kept immutable. New head learns relative chunk age.
No artificial document concatenation; fixed schedules, matched document bootstrap.
"""
import argparse,copy,json,pathlib,random,math,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation19'))
import memory1536 as prev
sys.path.insert(0,str(ROOT/'foundation20'))
from corpus20 import load
from fresh21 import fresh
from fresh19 import fresh as prior_fresh
from long_eval import long_pool
rc=prev.rc;tc=prev.tc
class Memory2048(prev.Memory1536):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.age=nn.Embedding(8,96);nn.init.zeros_(self.age.weight)
        for k in ('q','k','v','out'):
            z=nn.Linear(96,96,bias=False)
            if k=='out':nn.init.zeros_(z.weight)
            else:z.apply(self.init)
            setattr(self,'ext_'+k,z)
    def forward(self,x):
        n=x.shape[1]
        if n<=1536:return super().forward(x)
        assert n<=2048
        prefix=x[:,:-1536];tail=x[:,-1536:];base=super().forward(tail)
        h=self.hidden(tail[:,-96:])
        chunks=[prefix[:,i:i+96] for i in range(0,prefix.shape[1],96)]
        states=torch.cat([self.hidden(c)+self.age.weight[len(chunks)-i-1] for i,c in enumerate(chunks)],dim=1)
        def heads(t):return t.reshape(t.shape[0],t.shape[1],4,24).transpose(1,2)
        z=F.scaled_dot_product_attention(heads(self.ext_q(h)),heads(self.ext_k(states)),heads(self.ext_v(states)))
        delta=F.linear(self.ext_out(z.transpose(1,2).contiguous().reshape(x.shape[0],96,96)),self.embed.weight)
        # Prefix logits are not used in final-suffix training; still causal.
        return torch.cat([F.linear(states,self.embed.weight),base[:,:-96],base[:,-96:]+delta],dim=1)
def freeze(m):
    for n,p in m.named_parameters():p.requires_grad_(n.startswith(('ext_','age.')))
def batch(docs,r):
    rows=[]
    for _ in range(2):
        s=r.choice(docs);i=r.randrange(len(s)-2048);rows.append(list(s[i:i+2049]))
    a=torch.tensor(rows);y=a[:,1:].clone();y[:,:-96]=tc.PAD
    return a[:,:-1],y
@torch.no_grad()
def compare(m,docs,lengths):
    m.eval();rng=random.Random(2002048);data=[]
    for s in docs:
        positions=rng.sample(range(max(lengths),len(s)),min(4,len(s)-max(lengths)))
        if not positions:continue
        row={str(k):0. for k in lengths}
        for end in positions:
            for k in lengths:
                z=m(torch.tensor([s[end-k:end]]))[0,-1]
                row[str(k)]+=float(-z.log_softmax(-1)[s[end]])
        data.append((len(positions),row))
    if not data:return {'documents':0,'targets':0,'decision':'no eligible heldout stories'}
    n=sum(t for t,_ in data);stats={str(k):{'targets':n,'documents':len(data),'perplexity':math.exp(sum(r[str(k)] for _,r in data)/n)} for k in lengths}
    a,b=map(str,lengths[-2:]);d=[(t,r[b]-r[a]) for t,r in data]
    boots=[]
    for _ in range(800):
        rr=[rng.choice(d) for _ in d];boots.append(sum(v for _,v in rr)/sum(t for t,_ in rr))
    boots.sort();stats['paired_delta']={'mean':sum(v for _,v in d)/n,'bootstrap95':[boots[20],boots[779]],'unit':'document'}
    return stats
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger','tail','longtail'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(2102048);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    tc.CONTEXT=1536;tc.Model=prev.Memory1536
    for l in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'memory-step247640.pt');assert start==247640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'memory-fp32.safetensors')));rc.verify_quant(old,a.parent/'memory-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail,a.longtail)
    pool=[s for s in docs if len(s)>2048];assert len(pool)==3549
    fset,meta=fresh(a.out.parent/'fresh',tok)
    # All previously eligible 1536+ holdout documents were evaluated in F19.
    # Explicitly reuse this population with additional matched target positions.
    _,prior_meta=prior_fresh(a.out.parent/'prior',tok)
    longdocs,longmeta=long_pool(a.out.parent/'prior',tok,2048,512)
    prior1536,meta1536=long_pool(a.out.parent/'prior',tok,1536,512)
    prior=compare(old,prior1536,(384,768,1536))
    assert len(longdocs)>=8
    tc.CONTEXT=2048;m=Memory2048(old.vocab);o=tc.optimizer(m);dst=dict(m.named_parameters())
    with torch.no_grad():
        for n,v in old.named_parameters():dst[n].copy_(v);o.state[dst[n]]=copy.deepcopy(oo.state[v])
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        freeze(m);old.eval();m.eval();g=torch.Generator().manual_seed(2002048)
        for n in (96,192,384,768,1536):
            x=torch.randint(0,1028,(2,n),generator=g);assert torch.equal(old(x),m(x))
        x=torch.randint(0,1028,(2,2048),generator=g);assert torch.equal(old(x[:,-1536:])[:,-96:],m(x)[:,-96:])
        y=x.clone();y[:,-16:]=0;assert torch.allclose(m(x)[:,:-16],m(y)[:,:-16],atol=1e-5,rtol=0)
    tc.Model=Memory2048;tc.batch=batch;stages=[]
    for i,lr in enumerate((.0003,.00015,.000075),1):
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,pool,r,1000,'memory2048-rebased');step=start+1000*i
        cp=a.out/f'memory-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step);stages.append(tr)
    for n,v in old.named_parameters():assert torch.equal(v,dst[n]) and tc.state_equal(oo.state[v],o.state[dst[n]])
    assert compare(m,prior1536,(384,768,1536))==prior
    final=compare(m,longdocs,(768,1536,2048))
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    tc.train(x,xo,pool,xr,8,'uninterrupted');tc.train(y,yo,pool,yr,4,'interrupted-a')
    tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);tc.train(y,yo,pool,yr,4,'interrupted-b');tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'memory-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'memory-int8.safetensors');rc.verify_quant(m,a.out/'memory-int8.safetensors')
    report={'corpus':manifest,'training_documents':len(pool),'parent_step':start,'selected_step':step,'updates':3000,'stages':stages,'prior1536':prior,'long_holdout':longmeta,'prior1536_holdout':meta1536,'evaluation_scope':'reused F19 long-document population, new four-target-per-document sampling; not a new independent document split','fresh_ordinary_holdout':meta,'matched2048':final,'int8_matched2048':compare(qm,longdocs,(768,1536,2048)),'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':2048,'layers':2,'width':96,'ff':256,'memory_levels':[192,384,768,1536,2048]},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F21_MEMORY_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_ordinary_holdout','long_holdout','prior1536_holdout')}),flush=True)
if __name__=='__main__':main()
