"""Hierarchical frozen-memory extension. Exact legacy path for <=192 tokens.
Two independent residual heads for 193..384 and 385..768. Causal window
boundary is length-dependent, as in the parent; last-token tests use identical
suffix positions and fixed window lengths. No production promotion.
"""
import argparse,copy,json,math,pathlib,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation17'))
sys.path.insert(0,str(ROOT/'foundation18'))
import wide_memory as prev
from corpus23 import load
from fresh23 import fresh
rc=prev.rc;tc=prev.tc
class Memory768(prev.Memory192):
    def __init__(self,vocab):
        super().__init__(vocab)
        for level in (384,768):
            for part in ('q','k','v','out'):
                layer=nn.Linear(96,96,bias=False)
                if part=='out':nn.init.zeros_(layer.weight)
                else:layer.apply(self.init)
                setattr(self,f'long{level}_{part}',layer)
    def forward(self,x):
        n=x.shape[1]
        if n<=192:return super().forward(x)
        assert n<=768
        # Encode only complete preceding windows, plus a possible short first
        # window. Existing 192-token suffix path is preserved at initialization.
        prefix=x[:,:-192];last=x[:,-192:]
        base=super().forward(last)
        h=self.hidden(last[:,-96:])
        # Recover the parent's residual hidden representation, not its logits.
        p=self.hidden(last[:,:96])
        def heads(t):return t.reshape(t.shape[0],t.shape[1],4,24).transpose(1,2)
        mem=F.scaled_dot_product_attention(heads(self.memory_q(h)),heads(self.memory_k(p)),heads(self.memory_v(p)))
        h=h+self.memory_out(mem.transpose(1,2).contiguous().reshape(x.shape[0],96,96))
        chunks=[prefix[:,i:i+96] for i in range(0,prefix.shape[1],96)]
        states=torch.cat([self.hidden(c) for c in chunks],dim=1)
        level=384 if n<=384 else 768
        q,k,v,out=[getattr(self,f'long{level}_{j}') for j in ('q','k','v','out')]
        z=F.scaled_dot_product_attention(heads(q(h)),heads(k(states)),heads(v(states)))
        h=h+out(z.transpose(1,2).contiguous().reshape(x.shape[0],96,96))
        # Prefix logits computed independently per causal chunk. All training
        # and matched comparisons supervise only the final 96 positions.
        return torch.cat([F.linear(states,self.embed.weight),base[:,:96],F.linear(h,self.embed.weight)],dim=1)
def freeze(m):
    for k,p in m.named_parameters():p.requires_grad_(k.startswith('long'))
def migrate(old,oo):
    tc.CONTEXT=768;m=Memory768(old.vocab);o=tc.optimizer(m)
    with torch.no_grad():
        dest=dict(m.named_parameters())
        for k,p in old.named_parameters():
            q=dest[k];q.copy_(p);o.state[q]=copy.deepcopy(oo.state[p])
            assert torch.equal(q,p) and tc.state_equal(o.state[q],oo.state[p])
        for a,b in zip(o.param_groups,oo.param_groups):
            for k,v in b.items():
                if k!='params':a[k]=copy.deepcopy(v)
        freeze(m);old.eval();m.eval();g=torch.Generator().manual_seed(180768)
        for n in (1,32,96,97,144,192):
            x=torch.randint(0,1028,(2,n),generator=g);assert torch.equal(old(x),m(x))
        delta=0.
        for n in (193,384,385,768):
            x=torch.randint(0,1028,(2,n),generator=g)
            delta=max(delta,float((old(x[:,-192:])[:,-96:]-m(x)[:,-96:]).abs().max()))
            y=x.clone();y[:,-16:]=0
            assert torch.allclose(m(x)[:,:-16],m(y)[:,:-16],atol=1e-5,rtol=0)
        assert delta<1e-5
    return m,o,{'parent_parameters':sum(p.numel() for p in old.parameters()),'new_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'short_logits_exact':True,'initial_suffix_max_delta':delta,'causal_mask_passed':True}
def batch(pools,rng):
    length=384 if rng.random()<.5 else 768
    data=[]
    for _ in range(4):
        s=rng.choice(pools[length]);start=rng.randrange(len(s)-length);data.append(list(s[start:start+length+1]))
    a=torch.tensor(data,dtype=torch.long);y=a[:,1:].clone();y[:,:-96]=tc.PAD
    return a[:,:-1],y
@torch.no_grad()
def compare(m,docs,lengths):
    m.eval();nll={k:0. for k in lengths};n=0
    for s in docs:
        for end in range(max(lengths),len(s),96):
            for k in lengths:
                z=m(torch.tensor([s[end-k:end]]))[0,-1]
                nll[k]+=float(-z.log_softmax(-1)[s[end]])
            n+=1
    assert n>=32,n
    return {str(k):{'targets':n,'nll':v,'perplexity':math.exp(v/n)} for k,v in nll.items()}
def main():
    p=argparse.ArgumentParser()
    for k in ('parent','prefix','out','extension','ledger','tail','longtail','newtail','tail22','tail23'):p.add_argument(k,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(190768);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    tc.CONTEXT=192;tc.Model=prev.Memory192
    for l in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'memory-step207640.pt');assert start==207640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'memory-fp32.safetensors')))
    rc.verify_quant(old,a.parent/'memory-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    fset,meta=fresh(a.out.parent/'fresh',tok)
    tc.CONTEXT=96;base96=tc.evaluate(old,*fset);tc.CONTEXT=192;base192=tc.evaluate(old,*fset)
    m,o,migration=migrate(old,oo);tc.Model=Memory768
    tc.save_checkpoint(a.out/'memory-migrated.pt',m,o,r,start)
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail,a.longtail,a.newtail,a.tail22,a.tail23)
    pools={k:[s for s in docs if len(s)>k] for k in (384,768)}
    assert all(len(v)>1000 for v in pools.values())
    tc.batch=batch;stages=[];exposures=0
    for i,lr in enumerate((.0005,.00025,.00012),1):
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,pools,r,2000,'hierarchical-memory-'+str(i));exposures+=tr['target_exposures'];step=start+2000*i
        cp=a.out/f'memory-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        ev384=compare(m,sets[1][0],(192,384));ev768=compare(m,sets[1][0],(192,384,768))
        score=ev384['384']['nll']/ev384['384']['targets']+ev768['768']['nll']/ev768['768']['targets']
        stages.append({'step':step,'checkpoint':cp.name,'training':tr,'selection384':ev384,'selection768':ev768,'score':score})
        print('F23_WIDE_MEMORY_STAGE',json.dumps(stages[-1]),flush=True)
    best=min(stages,key=lambda s:s['score']);m,o,r,step=tc.load_checkpoint(a.out/best['checkpoint']);freeze(m)
    parents=dict(old.named_parameters())
    for k,p in m.named_parameters():
        if k in parents:assert torch.equal(p,parents[k]) and tc.state_equal(o.state[p],oo.state[parents[k]])
    tc.CONTEXT=96;short=tc.evaluate(m,*fset);tc.CONTEXT=192;mid=tc.evaluate(m,*fset)
    assert short==base96 and mid==base192
    # Use a separate length-enriched holdout, never stage selection.
    sys.path.insert(0,str(ROOT/'foundation19'))
    from long_eval import long_pool,paired
    longdocs,longmeta=long_pool(a.out.parent/'fresh',tok,768,1024)
    long384=compare(m,fset[0],(96,192,384));long768=paired(m,longdocs,(96,192,384,768))
    tc.CONTEXT=768
    x,xo,xr,_=tc.load_checkpoint(a.out/best['checkpoint']);y,yo,yr,_=tc.load_checkpoint(a.out/best['checkpoint']);freeze(x);freeze(y)
    tc.train(x,xo,pools,xr,8,'uninterrupted');tc.train(y,yo,pools,yr,4,'interrupted-a')
    tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);tc.train(y,yo,pools,yr,4,'interrupted-b');tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'memory-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'memory-int8.safetensors');rc.verify_quant(m,a.out/'memory-int8.safetensors')
    q384=compare(qm,fset[0],(96,192,384));q768=paired(qm,longdocs,(96,192,384,768))
    report={'parent_step':start,'selected_step':step,'selected_checkpoint':best['checkpoint'],'updates':6000,'additional_target_exposures':exposures,'migration':migration,'corpus':manifest,'eligible_docs':{str(k):len(v) for k,v in pools.items()},'stages':stages,'fresh_holdout':meta,'parent96':base96,'parent192':base192,'final96':short,'final192':mid,'long_holdout':longmeta,'matched384':long384,'matched768':long768,'int8_matched384':q384,'int8_matched768':q768,'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked','historical_admission':0}
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':768,'base_context':96,'layers':8,'width':96,'heads':4,'ff':768,'memory_levels':[192,384,768]},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F23_WIDE_MEMORY_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','fresh_holdout')}),flush=True)
if __name__=='__main__':main()
