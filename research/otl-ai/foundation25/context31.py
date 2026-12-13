"""Learned 256-position context migration with exact preservation of the 96-row prefix."""
import argparse,copy,json,math,pathlib,random,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from train30 import Wide,rc,tc,ROOT
from corpus30 import load
from fresh31 import fresh
from verify_models import checks,order_pairs,order_eval
def migrate(old,oo):
    tc.CONTEXT=256;new=Wide(old.vocab);no=tc.optimizer(new)
    dest=dict(new.named_parameters())
    with torch.no_grad():
        for name,p in old.named_parameters():
            q=dest[name]
            if name=='pos.weight':
                q[:96].copy_(p)
                # Initialize new rows at the mean of the final trained positions.
                q[96:].copy_(p[-16:].mean(0).expand_as(q[96:]))
            else:q.copy_(p)
            state={}
            for k,v in oo.state[p].items():
                if name=='pos.weight' and torch.is_tensor(v) and v.shape==p.shape:
                    state[k]=torch.cat((v,torch.zeros_like(q[96:])),0)
                    assert torch.equal(state[k][:96],v) and not state[k][96:].count_nonzero()
                else:state[k]=copy.deepcopy(v);assert tc.state_equal(state[k],v)
            no.state[q]=state
            assert torch.equal(q[:96] if name=='pos.weight' else q,p)
        for g,h in zip(no.param_groups,oo.param_groups):
            for k,v in h.items():
                if k!='params':g[k]=copy.deepcopy(v)
        old.eval();new.eval();r=torch.Generator().manual_seed(300001)
        delta=max(float((old(x)-new(x)).abs().max()) for x in [torch.randint(0,1028,(2,n),generator=r) for n in (1,16,96)])
        assert delta<1e-6,delta
        x=torch.randint(0,1028,(1,256),generator=r);y=x.clone();y[:,192:]=(y[:,192:]+1)%1028
        assert torch.allclose(new(x)[:,:192],new(y)[:,:192],rtol=0,atol=2e-5)
    return new,no,{'old_positions':96,'new_positions':256,'old_logits_max_delta':delta,'old_moments_exact':True,'new_position_moments_zero':True,'causal_mask_passed':True}
def train_curriculum(m,o,teacher,docs,r,steps,length,tag):
    """Short-context retention plus suffix distillation during progressive expansion."""
    m.train();teacher.eval();targets=0;losses=[]
    for i in range(steps):
        n=96 if r.random()<.5 else length
        data=[]
        for _ in range(8 if n==96 else 4):
            s=r.choice(docs)
            while len(s)<n+1:s=r.choice(docs)
            k=r.randrange(len(s)-n);data.append(list(s[k:k+n+1]))
        a=torch.tensor(data);x,y=a[:,:-1],a[:,1:]
        o.zero_grad(set_to_none=True);log=m(x)
        ce=F.cross_entropy(log.reshape(-1,1028),y.reshape(-1))
        with torch.no_grad():target=teacher(x[:,-96:])[:,-32:].log_softmax(-1)
        student=log[:,-32:].log_softmax(-1)
        kl=F.kl_div(student,target,log_target=True,reduction='sum')/(len(x)*32)
        if n==96:
            with torch.no_grad():short=teacher(x).log_softmax(-1)
            kl=F.kl_div(log.log_softmax(-1),short,log_target=True,reduction='sum')/(len(x)*n)
        loss=ce+(.8 if n==96 else .5)*kl
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        targets+=y.numel();losses.append(float(loss.detach()))
        if (i+1)%400==0:print('F31_CONTEXT_TRAIN',tag,i+1,sum(losses[-400:])/400,flush=True)
    return {'updates':steps,'target_exposures':targets,'length':length,'loss':sum(losses[-400:])/min(400,len(losses))}
@torch.no_grad()
def aligned(m,docs,context):
    """Exactly the same final 32 next-token targets at both context lengths."""
    m.eval();nll=0;count=0;rows=[list(s[:257]) for s in docs if len(s)>=257][:512]
    for i in range(0,len(rows),8):
        a=torch.tensor(rows[i:i+8]);x=a[:,256-context:256];y=a[:,225:257]
        z=m(x)[:,-32:]
        nll+=float(F.cross_entropy(z.reshape(-1,1028),y.reshape(-1),reduction='sum'));count+=y.numel()
    assert count>0
    return {'documents':len(rows),'targets':count,'context':context,'nll':nll,'perplexity':math.exp(nll/count)}
@torch.no_grad()
def prefix_probe(m,tok,context):
    """Construct equal-length token counterfactuals; fail closed on empty tests."""
    m.eval();rng=random.Random(310071);correct=both=ties=0;cases=[]
    groups={}
    for word in ('red','blue','green','yellow','black','white','pink','brown','gold','silver'):
        groups.setdefault(len(tok.encode(' '+word)),[]).append(word)
    colors=max(groups.values(),key=len);assert len(colors)>=2
    filler=tok.encode(' The children walked along a quiet path and watched the birds.')
    assert filler
    for i in range(96):
        a,b=rng.sample(colors,2)
        pre=[tc.BOS]+tok.encode(f'In story {i+1}, Mia kept the')
        tail=tok.encode(' Mia remembered the color of her key. It was')
        distance=110+(i%80)
        common=(filler*((distance+len(filler)-1)//len(filler)))[:distance]+tail
        ids=[pre+tok.encode(' '+v)+tok.encode(' key.')+common for v in (a,b)]
        assert len(ids[0])==len(ids[1]) and 110<len(ids[0])<=250
        assert ids[0]!=ids[1] and ids[0][-96:]==ids[1][-96:]
        def score(p,word):
            ans=tok.encode(' '+word);total=0.
            for j,k in enumerate(ans):
                x=torch.tensor([(p+ans[:j])[-context:]])
                total+=float(m(x)[0,-1].log_softmax(-1)[k])
            return total
        margins=[score(p,v)-score(p,w) for p,v,w in zip(ids,(a,b),(b,a))]
        wins=[z>0 for z in margins];correct+=sum(wins);both+=all(wins);ties+=sum(z==0 for z in margins)
        cases.append({'id':i,'length':len(ids[0]),'margins':margins})
    assert len(cases)==96
    return {'pairs':len(cases),'individual_correct':correct,'both_correct':both,'ties':ties,'context':context,'cases':cases}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger','tail','longtail','newtail','tail22','tail23','tail24','tail25','tail27','tail29'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(300019);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=Wide
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'model-step324640.pt');assert start==324640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'model-fp32.safetensors')));rc.verify_quant(old,a.parent/'model-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    fset,meta=fresh(a.out.parent/'fresh',tok)
    baseline={'short':tc.evaluate(old,*fset),'aligned':aligned(old,fset[0],96),'probe':prefix_probe(old,tok,96)}
    m,o,migration=migrate(old,oo);teacher=old.eval();del oo
    for v in teacher.parameters():v.requires_grad_(False)
    tc.save_checkpoint(a.out/'model-migrated.pt',m,o,r,start)
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail,a.longtail,a.newtail,a.tail22,a.tail23,a.tail24,a.tail25,a.tail27,a.tail29)
    stages=[];total=0
    for i,(lr,length) in enumerate(((.000025,128),(.000018,192),(.000012,256)),1):
        for g in o.param_groups:g['lr']=lr
        tr=train_curriculum(m,o,teacher,docs,r,4000,length,'foundation31-context256');total+=tr['target_exposures'];step=start+4000*i
        cp=a.out/f'model-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        selection=aligned(m,sets[1][0],256);tc.CONTEXT=96;selection['short']=tc.evaluate(m,*sets[1]);tc.CONTEXT=256;stages.append({'step':step,'training':tr,'selection':selection,'checkpoint':cp.name})
        print('F31_CONTEXT_STAGE',json.dumps(stages[-1]),flush=True)
    best=min(stages,key=lambda x:x['selection']['nll']/x['selection']['targets']+x['selection']['short']['nll']/x['selection']['short']['targets']);cp=a.out/best['checkpoint'];m,o,r,step=tc.load_checkpoint(cp)
    x,xo,xr,_=tc.load_checkpoint(cp);y,yo,yr,_=tc.load_checkpoint(cp)
    train_curriculum(x,xo,teacher,docs,xr,8,256,'uninterrupted');train_curriculum(y,yo,teacher,docs,yr,4,256,'interrupted-a')
    temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);train_curriculum(y,yo,teacher,docs,yr,4,256,'interrupted-b');temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    del x,xo,y,yo
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'model-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'model-int8.safetensors');rc.verify_quant(m,a.out/'model-int8.safetensors')
    def measure(model):
        tc.CONTEXT=96
        short=tc.evaluate(model,*fset)
        tc.CONTEXT=256
        return {'short':short,'aligned96':aligned(model,fset[0],96),'aligned256':aligned(model,fset[0],256),'probe':prefix_probe(model,tok,256),'long':tc.evaluate(model,*fset)}
    config={'vocab':1028,'context':256,'layers':8,'width':96,'heads':4,'ff':768,'tied_embedding':True}
    report={'config':config,'parent_step':start,'selected_step':step,'actual_updates':12000,'additional_target_exposures':total,'migration':migration,'corpus':manifest,'stages':stages,'baseline':baseline,'final':measure(m),'int8':measure(qm),'fresh_holdout':meta,'recovery_bit_exact':True,'promotion':'blocked'}
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n');(a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F31_CONTEXT_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fresh_holdout','stages')}),flush=True)
if __name__=='__main__':main()
