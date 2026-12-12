"""Function-preserving depth expansion from step60640: 2 to 8 causal blocks."""
import argparse,copy,json,pathlib,sys,random
import torch
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation13'));import resume_control as rc
sys.path.insert(0,str(ROOT/'foundation14'));import diagnostics as diag
from corpus import load as load_corpus
tc=rc.tc;BaseModel=tc.Model
class DeepModel(BaseModel):
    def __init__(self,vocab):
        super().__init__(vocab)
        for i in range(6):
            block=tc.Block();block.apply(self.init);self.blocks.append(block)
def migrate(parent,opt):
    new=DeepModel(parent.vocab);newopt=tc.optimizer(new)
    old=dict(parent.named_parameters());dest=dict(new.named_parameters())
    with torch.no_grad():
        for k,p in old.items():
            q=dest[k];q.copy_(p);assert torch.equal(q,p)
            newopt.state[q]=copy.deepcopy(opt.state[p]);assert tc.state_equal(newopt.state[q],opt.state[p])
        for b in list(new.blocks)[2:]:
            b.proj.weight.zero_();b.proj.bias.zero_();b.ff[-1].weight.zero_();b.ff[-1].bias.zero_()
        for g,prev in zip(newopt.param_groups,opt.param_groups):
            for k,v in prev.items():
                if k!='params':g[k]=copy.deepcopy(v)
        parent.eval();new.eval();rng=torch.Generator().manual_seed(15008);delta=0.
        for n in (1,32,96):
            x=torch.randint(0,1028,(4,n),generator=rng);delta=max(delta,float((parent(x)-new(x)).abs().max()))
        assert delta<1e-6
        x=torch.randint(0,1028,(2,96),generator=rng);y=x.clone();y[:,64:]=0
        assert torch.allclose(new(x)[:,:64],new(y)[:,:64],atol=1e-5,rtol=0)
    return new,newopt,{'preserved_tensors':len(old),'preserved_parameters':sum(p.numel() for p in old.values()),'new_tensors':len(dest)-len(old),'new_parameter_optimizer_state':'lazy AdamW initialization at first update','new_residual_blocks':6,'max_logit_delta':delta,'causal_mask_passed':True}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(15008);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    old,oo,r,start=tc.load_checkpoint(a.parent/'control1028-step60640.pt');assert start==60640
    assert tc.state_equal(old.state_dict(),load_file(str(a.parent/'control1028-fp32.safetensors')))
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'depth-valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    base=rc.evaluate(old,sets);base_diag=diag.evaluate(old,tok,96);base_gen=diag.generations(old,tok,96)
    m,o,migration=migrate(old,oo);tc.Model=DeepModel
    tc.save_checkpoint(a.out/'depth8-migrated.pt',m,o,r,start)
    docs,manifest=load_corpus(a.prefix,a.extension,a.ledger,tok);tc.batch=rc.packed_batch
    stages=[];exposures=0
    for i,lr in enumerate((.0002,.00012,.00008),1):
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,docs,r,4000,'depth8-'+str(i));exposures+=tr['target_exposures'];step=start+i*4000
        cp=a.out/f'depth8-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        ev=tc.evaluate(m,*sets[1]);stages.append({'checkpoint':cp.name,'step':step,'training':tr,'selection':ev})
        print('DEPTH_STAGE',json.dumps(stages[-1]),flush=True)
    best=min(stages,key=lambda s:s['selection']['bits_per_utf8_byte'])
    m,o,r,step=tc.load_checkpoint(a.out/best['checkpoint'])
    final=rc.evaluate(m,sets);final_diag=diag.evaluate(m,tok,96);final_gen=diag.generations(m,tok,96)
    x,xo,xr,_=tc.load_checkpoint(a.out/best['checkpoint']);y,yo,yr,_=tc.load_checkpoint(a.out/best['checkpoint'])
    tc.train(x,xo,docs,xr,8,'uninterrupted');tc.train(y,yo,docs,yr,4,'interrupted-a')
    temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);tc.train(y,yo,docs,yr,4,'interrupted-b');temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'depth8-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'depth8-int8.safetensors');rc.verify_quant(m,a.out/'depth8-int8.safetensors');quant=rc.evaluate(qm,sets)
    config={'vocab':1028,'context':96,'layers':8,'width':96,'heads':4,'ff':256,'tied_embedding':True}
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    report={'scope':'independent depth expansion; not historical continuation','config':config,'parameters':sum(p.numel() for p in m.parameters()),'migration':migration,'prior_updates':start,'additional_updates':12000,'additional_target_exposures':exposures,'selected_step':step,'selected_checkpoint':best['checkpoint'],'corpus':manifest,'stages':stages,'baseline':base,'final_fp32':final,'final_int8_storage_dequantized':quant,'baseline_diagnostics':base_diag,'final_diagnostics':final_diag,'baseline_generation':base_gen,'final_generation':final_gen,'recovery_bit_exact':True,'promotion':'blocked','historical_continuation_admitted_tokens':0}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('DEPTH_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','baseline_diagnostics','final_diagnostics','baseline_generation','final_generation')}),flush=True)
    print('DEPTH_DIAGNOSTICS',json.dumps({k:report[k]['metrics'] for k in ('baseline_diagnostics','final_diagnostics','baseline_generation','final_generation')}),flush=True)
if __name__=='__main__':main()
