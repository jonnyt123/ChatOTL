"""Expand all eight FFNs from 256 to 768 using function-preserving zero columns.
The 8-layer parent is immutable. Existing optimizer moments are copied exactly.
"""
import copy,json,pathlib,sys,argparse
import torch
from torch import nn
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation15'));import depth
from corpus import load as load_corpus
from fresh_eval import fresh
rc=depth.rc;tc=rc.tc;diag=depth.diag
Deep=depth.DeepModel
class WideFF(Deep):
    def __init__(self,vocab):
        super().__init__(vocab)
        for b in self.blocks:
            b.ff=nn.Sequential(nn.Linear(96,768),nn.GELU(),nn.Linear(768,96))
            b.ff.apply(self.init)
def expand(old,oo):
    m=WideFF(old.vocab);o=tc.optimizer(m)
    prior=dict(old.named_parameters());dest=dict(m.named_parameters());expanded=0
    with torch.no_grad():
        for name,p in prior.items():
            q=dest[name]
            if q.shape==p.shape:idx=tuple(slice(None) for _ in p.shape);q.copy_(p)
            elif name.endswith('ff.0.weight') or name.endswith('ff.0.bias'):
                idx=(slice(0,256),)+tuple(slice(None) for _ in p.shape[1:]);q[idx].copy_(p);expanded+=1
            elif name.endswith('ff.2.weight'):
                idx=(slice(None),slice(0,256));q.zero_();q[idx].copy_(p);expanded+=1
            else:raise ValueError(name)
            assert torch.equal(q[idx],p)
            state={}
            for k,v in oo.state[p].items():
                if torch.is_tensor(v) and v.shape==p.shape and q.shape!=p.shape:
                    z=torch.zeros_like(q);z[idx].copy_(v);assert torch.equal(z[idx],v) and z.count_nonzero()==v.count_nonzero();state[k]=z
                else:state[k]=copy.deepcopy(v);assert tc.state_equal(state[k],v)
            o.state[q]=state
        for g,prev in zip(o.param_groups,oo.param_groups):
            for k,v in prev.items():
                if k!='params':g[k]=copy.deepcopy(v)
        old.eval();m.eval();g=torch.Generator().manual_seed(160768);err=0.
        for n in (1,32,96):
            x=torch.randint(0,1028,(4,n),generator=g)
            err=max(err,float((old(x)-m(x)).abs().max()))
        assert err<1e-4,err
        assert expanded==24
    return m,o,{'old_parameters':sum(p.numel() for p in old.parameters()),'new_parameters':sum(p.numel() for p in m.parameters()),'expanded_tensors':expanded,'old_rows_and_moments_exact':True,'new_moments_zero':True,'max_logit_delta':err}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(160768);torch.use_deterministic_algorithms(True)
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    tc.Model=Deep
    old,oo,r,start=tc.load_checkpoint(a.parent/'depth8-step72640.pt');assert start==72640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'depth8-fp32.safetensors')))
    rc.verify_quant(old,a.parent/'depth8-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'wide-valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    freshset,freshmeta=fresh(a.out.parent/'wide-fresh',tok)
    base=rc.evaluate(old,sets);basefresh=tc.evaluate(old,*freshset)
    m,o,migration=expand(old,oo);tc.Model=WideFF
    tc.save_checkpoint(a.out/'wideff-migrated.pt',m,o,r,start)
    docs,manifest=load_corpus(a.prefix,a.extension,a.ledger,tok);tc.batch=rc.packed_batch
    stages=[];exposures=0
    for i,lr in enumerate((.0002,.00015,.0001,.00006),1):
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,docs,r,6000,'wideff-'+str(i));exposures+=tr['target_exposures'];step=start+i*6000
        cp=a.out/f'wideff-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        ev=tc.evaluate(m,*sets[1]);stages.append({'checkpoint':cp.name,'step':step,'training':tr,'selection':ev});print('WIDE_STAGE',json.dumps(stages[-1]),flush=True)
    best=min(stages,key=lambda s:s['selection']['bits_per_utf8_byte'])
    m,o,r,step=tc.load_checkpoint(a.out/best['checkpoint'])
    final=rc.evaluate(m,sets);finalfresh=tc.evaluate(m,*freshset)
    x,xo,xr,_=tc.load_checkpoint(a.out/best['checkpoint']);y,yo,yr,_=tc.load_checkpoint(a.out/best['checkpoint'])
    tc.train(x,xo,docs,xr,8,'uninterrupted');tc.train(y,yo,docs,yr,4,'interrupted-a')
    temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);tc.train(y,yo,docs,yr,4,'interrupted-b');temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'wideff-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'wideff-int8.safetensors');rc.verify_quant(m,a.out/'wideff-int8.safetensors')
    quant=rc.evaluate(qm,sets);quantfresh=tc.evaluate(qm,*freshset)
    config={'vocab':1028,'context':96,'layers':8,'width':96,'heads':4,'ff':768,'tied_embedding':True}
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    report={'parent_commit':'60792d16b7b034efbc4fe292e304779989dfe1bc','config':config,'migration':migration,'prior_updates':start,'additional_updates':24000,'additional_target_exposures':exposures,'selected_step':step,'selected_checkpoint':best['checkpoint'],'corpus':manifest,'stages':stages,'baseline':base,'final_fp32':final,'final_int8_storage_dequantized':quant,'fresh_holdout':freshmeta,'baseline_fresh':basefresh,'final_fresh':finalfresh,'int8_fresh':quantfresh,'diagnostics':diag.evaluate(m,tok,96),'generation':diag.generations(m,tok,96),'recovery_bit_exact':True,'promotion':'blocked','historical_continuation_admitted_tokens':0}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('WIDE_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','diagnostics','generation','fresh_holdout')}),flush=True)
if __name__=='__main__':main()
