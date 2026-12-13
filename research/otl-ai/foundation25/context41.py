"""Frozen local language model plus zero-initialized causal long-context residual.
Local windows use a fixed 32-token stride, not future-dependent positions.
"""
import argparse,copy,json,pathlib,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from context31 import aligned,prefix_probe,Wide,rc,tc,ROOT
from corpus30 import load
from context34 import retrieval_pairs as old_pairs
from fresh34 import fresh
class LongAdapter(Wide):
    def __init__(self,vocab):
        saved=tc.CONTEXT;tc.CONTEXT=96
        try:super().__init__(vocab)
        finally:tc.CONTEXT=saved
        self.long_qkv=nn.Linear(96,288);self.long_out=nn.Linear(96,96)
        self.long_norm=nn.LayerNorm(96)
        nn.init.zeros_(self.long_out.weight);nn.init.zeros_(self.long_out.bias)
    def local(self,x):
        T=x.shape[1]
        with torch.no_grad():
            def encode(a):return self.norm(self.blocks(self.embed(a)+self.pos(torch.arange(a.shape[1],device=a.device))))
            parts=[encode(x[:,:96])]
            for start in range(96,T,32):
                end=min(start+32,T);left=start-64
                parts.append(encode(x[:,left:end])[:,64:])
            return torch.cat(parts,1)
    def forward(self,x):
        h=self.local(x);B,T,D=h.shape
        if T<=96:return F.linear(h,self.embed.weight)
        q,k,v=self.long_qkv(self.long_norm(h)).view(B,T,3,4,D//4).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).contiguous().view(B,T,D)
        mask=(torch.arange(T,device=x.device)>=96)[None,:,None]
        return F.linear(h+self.long_out(a)*mask,self.embed.weight)
def freeze(m):
    for n,p in m.named_parameters():p.requires_grad_(n.startswith('long_'))
def migrate(old,oo):
    m=LongAdapter(old.vocab);o=tc.optimizer(m);dst=dict(m.named_parameters())
    with torch.no_grad():
        for k,v in old.named_parameters():
            dst[k].copy_(v);o.state[dst[k]]=copy.deepcopy(oo.state[v]);assert torch.equal(dst[k],v)
        for g,h in zip(o.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        old.eval();m.eval();x=torch.randint(0,1028,(2,256))
        short=max(float((old(x[:,:n])-m(x[:,:n])).abs().max()) for n in (1,32,96))
        aligned_delta=float((old(x[:,-96:])[:,-32:]-m(x)[:,-32:]).abs().max())
        assert short<1e-5 and aligned_delta<1e-5,(short,aligned_delta)
        y=x.clone();y[:,193:]=(y[:,193:]+1)%1028
        causal=float((m(x)[:,:193]-m(y)[:,:193]).abs().max());assert causal<2e-4,causal
    return m,o,{'short_logit_delta':short,'aligned_last32_logit_delta':aligned_delta,'causal_mask_delta':causal}
def retrieval_pairs(tok,n,seed,held):
    """Lexically disjoint templates and two independent distant attributes.
    Counterfactual worlds change exactly one attribute; same last 96 tokens.
    """
    import random
    rng=random.Random(seed);rows=[];seen=set()
    values=('red','blue','green','yellow','black','white','pink','brown','gold','silver') if held else ('orange','purple','gray','violet','cream','navy','teal','beige')
    names=('Nora','Hugo','Milo','Cora') if held else ('Sam','Lily','Ben','Anna')
    groups={}
    for v in values:groups.setdefault(len(tok.encode(' '+v)),[]).append(v)
    colors=max(groups.values(),key=len);assert len(colors)>=3
    fillers=(' They stopped at a small shop.',' Later they sat on a wooden bench.',' The sky grew dark and they went home.',' A bird sang softly in the garden.') if held else (' They walked near the river.',' Then they played beside a tree.',' Their friends came to visit.',' After lunch they went outside.')
    while len(rows)<n:
        a,b,c=rng.sample(colors,3);name,other=rng.sample(names,2);idx=rng.randrange(1000000)
        obj,decoy=rng.choice((('bag','hat'),('box','coat'),('shoe','cup')))
        if held:
            pre=[tc.BOS]+tok.encode(f'Note {idx}. The {obj} belonging to {name} was')
            middle=tok.encode(f'. The {decoy} belonging to {other} was {c}.')
            tail=tok.encode(f' Which color described the {obj} belonging to {name}? The color was')
        else:
            pre=[tc.BOS]+tok.encode(f'Story {idx}. {name} owned a')
            middle=tok.encode(f' {obj}. {other} owned a {c} {decoy}.')
            tail=tok.encode(f' {name} thought about the {obj}. Its color was')
        filler=[]
        while len(filler)<170:filler.extend(tok.encode(rng.choice(fillers)))
        d=rng.randrange(108,153);common=middle+filler[:d]+tail
        x,y=[pre+tok.encode(' '+v)+common for v in (a,b)]
        aa,bb=[tok.encode(' '+v) for v in (a,b)]
        if len(x)+len(aa)>256 or len(x)<=96 or len(x)!=len(y) or x[-96:]!=y[-96:]:continue
        key=tuple(x)
        if key in seen:continue
        seen.add(key);rows.append((x,y,aa,bb))
    return rows
def score(m,x,a,b):
    assert len(a)==len(b)
    z=torch.tensor([x+a[:-1],x+b[:-1]])
    log=m(z)[:,len(x)-1:].log_softmax(-1)
    return log[0].gather(1,torch.tensor(a)[:,None]).sum(),log[1].gather(1,torch.tensor(b)[:,None]).sum()
@torch.no_grad()
def retrieval_eval(m,rows):
    m.eval();wins=both=0
    for x,y,a,b in rows:
        p,q=score(m,x,a,b);r,s=score(m,y,b,a)
        flags=(bool(p>q),bool(r>s));wins+=sum(flags);both+=all(flags)
    return {'pairs':len(rows),'individual_correct':wins,'both_correct':both}
def train(m,o,docs,r,steps,pairs,offset):
    m.train();total=0;retrieval=0;losses=[]
    for i in range(steps):
        n=r.choice((128,192,256));data=[]
        for _ in range(4):
            s=r.choice(docs)
            while len(s)<n+1:s=r.choice(docs)
            k=r.randrange(len(s)-n);data.append(list(s[k:k+n+1]))
        a=torch.tensor(data);x,y=a[:,:-1],a[:,1:]
        o.zero_grad(set_to_none=True);z=m(x)[:,96:];target=y[:,96:]
        loss=F.cross_entropy(z.reshape(-1,1028),target.reshape(-1))
        if (offset+i)%3!=2:
            p,q,a,b=r.choice(pairs);u,v=score(m,p,a,b);w,z=score(m,q,b,a)
            loss=loss+.4*(F.softplus(1-u+v)+F.softplus(1-w+z))-.05*(u+w)/len(a)
            retrieval+=2
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        total+=target.numel();losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F41_LONG_TRAIN',i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'target_exposures':total,'retrieval_examples':retrieval,'last_loss':sum(losses[-min(400,len(losses)):])/min(400,len(losses))}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger','tail','longtail','newtail','tail22','tail23','tail24','tail25','tail27','tail29'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(330019);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=LongAdapter
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'model-step372640.pt');assert start==372640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'model-fp32.safetensors')));rc.verify_quant(old,a.parent/'model-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    fset,meta=fresh(a.out.parent/'fresh',tok)
    baseline={'short':tc.evaluate(old,*fset),'aligned96':aligned(old,fset[0],96),'probe':prefix_probe(old,tok,96)}
    m,o=old,oo;freeze(m);tc.Model=LongAdapter; migration={'same_architecture':True}
    pairs=old_pairs(tok,4096,340071,False)+retrieval_pairs(tok,4096,380071,False);held=retrieval_pairs(tok,192,380072,True)
    prior_held=old_pairs(tok,192,340072,True);select=retrieval_pairs(tok,128,380073,False)
    assert not {tuple(v[0]) for v in select}&{tuple(v[0]) for v in pairs}
    assert not {tuple(v[0]) for v in pairs}&{tuple(v[0]) for v in held}
    baseline['retrieval']=retrieval_eval(m,held);baseline['prior_retrieval']=retrieval_eval(m,prior_held);baseline['aligned256']=aligned(m,fset[0],256)
    frozen={k:v.detach().clone() for k,v in m.named_parameters() if not v.requires_grad}
    moments={k:copy.deepcopy(o.state[v]) for k,v in m.named_parameters() if k in frozen}
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail,a.longtail,a.newtail,a.tail22,a.tail23,a.tail24,a.tail25,a.tail27,a.tail29)
    # Verify the exact interruption boundary before spending a sustained run.
    x,xo,xr,_=tc.load_checkpoint(a.parent/'model-step372640.pt');y,yo,yr,_=tc.load_checkpoint(a.parent/'model-step372640.pt');freeze(x);freeze(y)
    train(x,xo,docs,xr,8,pairs,start);train(y,yo,docs,yr,4,pairs,start);tmp=a.out/'preflight-recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,start+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,docs,yr,4,pairs,start+4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    del x,xo,xr,y,yo,yr
    print('F41_CONTEXT_RECOVERY_PREFLIGHT passed',flush=True)
    stages=[];total=0
    for i,lr in enumerate((.00015,.0001,.00005,.000025),1):
        for g in o.param_groups:g['lr']=lr
        tr=train(m,o,docs,r,3000,pairs,start+(i-1)*3000);total+=tr['target_exposures'];step=start+i*3000
        cp=a.out/f'model-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        stages.append({'step':step,'training':tr,'selection':aligned(m,sets[1][0],256),'retrieval_selection':retrieval_eval(m,select),'checkpoint':cp.name})
    eligible=[z for z in stages if z['selection']['perplexity']<=stages[0]['selection']['perplexity']*1.01]
    best=max(eligible,key=lambda z:(z['retrieval_selection']['both_correct'],-z['selection']['nll']));cp=a.out/best['checkpoint'];m,o,r,step=tc.load_checkpoint(cp);freeze(m)
    for k,v in m.named_parameters():
        if k in frozen:assert torch.equal(v,frozen[k]) and tc.state_equal(o.state[v],moments[k])
    assert tc.evaluate(m,*fset)==baseline['short']
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp);freeze(x);freeze(y)
    train(x,xo,docs,xr,8,pairs,step);train(y,yo,docs,yr,4,pairs,step);tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);freeze(y);train(y,yo,docs,yr,4,pairs,step+4);tmp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'model-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'model-int8.safetensors');rc.verify_quant(m,a.out/'model-int8.safetensors')
    def measure(model):
        tc.CONTEXT=96;short=tc.evaluate(model,*fset)
        tc.CONTEXT=256;long=tc.evaluate(model,*fset)
        tc.CONTEXT=96
        return {'short':short,'aligned256':aligned(model,fset[0],256),'long':long,'probe':prefix_probe(model,tok,256),'retrieval':retrieval_eval(model,held),'prior_retrieval':retrieval_eval(model,prior_held)}
    report={'config':{'vocab':1028,'context':256,'local_context':96,'local_stride':32,'architecture':'LongAdapter'},'parent_step':start,'selected_step':step,'actual_updates':12000,'additional_target_exposures':total,'migration':migration,'corpus':manifest,'stages':stages,'baseline':baseline,'final':measure(m),'int8':measure(qm),'fresh_holdout':meta,'frozen_parent_and_moments_exact':True,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'config.json').write_text(json.dumps(report['config'],indent=2)+'\n');(a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F41_CONTEXT_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','stages','corpus')}),flush=True)
if __name__=='__main__':main()
