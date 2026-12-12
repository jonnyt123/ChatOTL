"""Frozen 96-token model plus causal previous-window memory adapter.
Short input path is untouched; long input path has a separately trained residual.
"""
import argparse,copy,json,math,pathlib,sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation16'));sys.path.insert(0,str(ROOT/'foundation15'))
import depth,wideff
sys.path.insert(0,str(ROOT/'foundation17'))
sys.path.insert(0,str(ROOT/'foundation21'))
from corpus21 import load
from fresh22 import fresh
from context_suffix import suffix_eval
rc=depth.rc;tc=rc.tc;Base=wideff.WideFF
class Memory192(Base):
    def __init__(self,vocab):
        super().__init__(vocab)
        if self.pos.num_embeddings!=96:
            self.pos=nn.Embedding(96,96);self.pos.apply(self.init)
        self.memory_q=nn.Linear(96,96,bias=False)
        self.memory_k=nn.Linear(96,96,bias=False)
        self.memory_v=nn.Linear(96,96,bias=False)
        self.memory_out=nn.Linear(96,96,bias=False)
        for x in (self.memory_q,self.memory_k,self.memory_v):x.apply(self.init)
        nn.init.zeros_(self.memory_out.weight)
    def hidden(self,x):
        return self.norm(self.blocks(self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))))
    def forward(self,x):
        if x.shape[1]<=96:return super().forward(x)
        assert x.shape[1]<=192
        prefix,suffix=x[:,:-96],x[:,-96:]
        p=self.hidden(prefix);h=self.hidden(suffix)
        # Every prefix position precedes every suffix position. Base blocks remain causal.
        q=self.memory_q(h).view(x.shape[0],96,4,24).transpose(1,2)
        k=self.memory_k(p).view(x.shape[0],prefix.shape[1],4,24).transpose(1,2)
        v=self.memory_v(p).view(x.shape[0],prefix.shape[1],4,24).transpose(1,2)
        mem=F.scaled_dot_product_attention(q,k,v).transpose(1,2).contiguous().view(x.shape[0],96,96)
        h=h+self.memory_out(mem)
        return F.linear(torch.cat([p,h],dim=1),self.embed.weight)
def migrate(old,oo):
    tc.CONTEXT=192;m=Memory192(old.vocab);o=tc.optimizer(m)
    oldp=dict(old.named_parameters());newp=dict(m.named_parameters())
    with torch.no_grad():
        for k,p in oldp.items():
            q=newp[k];q.copy_(p);q.requires_grad_(False);o.state[q]=copy.deepcopy(oo.state[p])
            assert torch.equal(q,p) and tc.state_equal(o.state[q],oo.state[p])
        for g,prev in zip(o.param_groups,oo.param_groups):
            for k,v in prev.items():
                if k!='params':g[k]=copy.deepcopy(v)
        old.eval();m.eval();g=torch.Generator().manual_seed(170192)
        delta=0.
        for n in (1,32,96,97,144,192):
            x=torch.randint(0,1028,(4,n),generator=g)
            v=old(x[:,-96:]);z=m(x)[:,-min(n,96):]
            delta=max(delta,float((v-z).abs().max()))
            if n>96:
                y=x.clone();y[:,-16:]=0
                assert torch.allclose(m(y)[:,:-16],m(x)[:,:-16],atol=1e-5,rtol=0)
        assert delta<1e-6
    return m,o,{'short_logits_exact':delta==0,'max_initial_delta':delta,'frozen_parent_parameters':sum(p.numel() for p in old.parameters()),'memory_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'causal_mask_passed':True}
def freeze(m):
    for n,p in m.named_parameters():p.requires_grad_(n.startswith('memory_'))
def batch(docs,rng):
    data=[]
    for _ in range(8):
        s=rng.choice(docs);start=rng.randrange(len(s)-192);data.append(list(s[start:start+193]))
    a=torch.tensor(data,dtype=torch.long);y=a[:,1:].clone();y[:,:96]=tc.PAD
    return a[:,:-1],y
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger','tail','longtail','newtail'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(180192);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);tc.CONTEXT=96;tc.Model=Base
    for l in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'model-step204640.pt');assert start==204640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'model-fp32.safetensors')))
    rc.verify_quant(old,a.parent/'model-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    freshset,meta=fresh(a.out.parent/'fresh',tok)
    base=tc.evaluate(old,*freshset);base_suffix=suffix_eval(old,freshset[0],96)
    m,o,migration=migrate(old,oo);tc.Model=Memory192
    tc.save_checkpoint(a.out/'memory-migrated.pt',m,o,r,start)
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail,a.longtail,a.newtail);docs=[s for s in docs if len(s)>=193];tc.batch=batch
    stages=[];exposures=0
    for i,lr in enumerate((.0005,.00025,.000125),1):
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,docs,r,1000,'memory-'+str(i));exposures+=tr['target_exposures'];step=start+i*1000
        cp=a.out/f'memory-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        ev=suffix_eval(m,sets[1][0],192)
        stages.append({'step':step,'checkpoint':cp.name,'training':tr,'selection_suffix':ev});print('MEMORY_STAGE',json.dumps(stages[-1]),flush=True)
    best=min(stages,key=lambda s:s['selection_suffix']['perplexity']);m,o,r,step=tc.load_checkpoint(a.out/best['checkpoint']);freeze(m)
    parent=dict(old.named_parameters())
    for n,p in m.named_parameters():
        if n in parent:assert torch.equal(p,parent[n]) and tc.state_equal(o.state[p],oo.state[parent[n]])
    tc.CONTEXT=96;short=tc.evaluate(m,*freshset);assert abs(short['nll']-base['nll'])<.01
    short_suffix=suffix_eval(m,freshset[0],96);long_suffix=suffix_eval(m,freshset[0],192)
    assert base_suffix['targets']==short_suffix['targets']==long_suffix['targets']
    tc.CONTEXT=192;full=tc.evaluate(m,*freshset)
    x,xo,xr,_=tc.load_checkpoint(a.out/best['checkpoint']);y,yo,yr,_=tc.load_checkpoint(a.out/best['checkpoint']);freeze(x);freeze(y)
    tc.train(x,xo,docs,xr,8,'uninterrupted');tc.train(y,yo,docs,yr,4,'interrupted-a')
    temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);freeze(y);tc.train(y,yo,docs,yr,4,'interrupted-b');temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'memory-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'memory-int8.safetensors');rc.verify_quant(m,a.out/'memory-int8.safetensors')
    qlong=suffix_eval(qm,freshset[0],192);qfull=tc.evaluate(qm,*freshset)
    report={'parent_step':start,'selected_step':step,'selected_checkpoint':best['checkpoint'],'updates':3000,'additional_target_exposures':exposures,'migration':migration,'corpus':manifest,'eligible_long_documents':len(docs),'stages':stages,'fresh_holdout':meta,'parent_fresh96':base,'final_fresh96':short,'final_fresh192':full,'parent_suffix96':base_suffix,'final_suffix96':short_suffix,'final_suffix192':long_suffix,'int8_suffix192':qlong,'int8_fresh192':qfull,'frozen_parent_weights_and_optimizer_exact':True,'recovery_bit_exact':True,'promotion':'blocked','historical_admission':0}
    (a.out/'config.json').write_text(json.dumps({'vocab':1028,'context':192,'base_context':96,'layers':8,'width':96,'heads':4,'ff':768,'memory_adapter':'previous-window causal cross-attention'},indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F22_WIDE_MEMORY_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','fresh_holdout')}),flush=True)
if __name__=='__main__':main()
