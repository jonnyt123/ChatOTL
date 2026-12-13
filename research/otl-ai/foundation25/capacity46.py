"""Foundation17 capacity continuation, preserving all prior learned rows.
Every stage retained, fresh test not used for selection. Research only.
"""
import argparse,copy,json,pathlib,sys
import torch
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation16'));sys.path.insert(0,str(ROOT/'foundation15'))
import depth,wideff
sys.path.insert(0,str(ROOT/'foundation17'))
sys.path.insert(0,str(ROOT/'foundation21'))
sys.path.insert(0,str(ROOT/'foundation22'))
sys.path.insert(0,str(ROOT/'foundation23'))
sys.path.insert(0,str(ROOT/'foundation24'))
from corpus30 import load
from fresh34 import fresh
from verify_models import checks,order_pairs,order_eval
rc=depth.rc;tc=rc.tc;diag=depth.diag
Base=depth.BaseModel;Wide=wideff.WideFF
class Deep12(Wide):
    def __init__(self,vocab):
        super().__init__(vocab)
        for i in range(4):
            b=tc.Block()
            b.ff=torch.nn.Sequential(torch.nn.Linear(96,768),torch.nn.GELU(),torch.nn.Linear(768,96))
            b.apply(self.init);self.blocks.append(b)
class Wide1536(Wide):
    def __init__(self,vocab):
        super().__init__(vocab)
        for b in self.blocks:
            b.ff=torch.nn.Sequential(torch.nn.Linear(96,1536),torch.nn.GELU(),torch.nn.Linear(1536,96))
            b.ff.apply(self.init)
def expand(old,oo):
    m=Wide1536(old.vocab);o=tc.optimizer(m)
    prior=dict(old.named_parameters());dest=dict(m.named_parameters());expanded=0
    with torch.no_grad():
        for name,p in prior.items():
            q=dest[name]
            if q.shape==p.shape:idx=tuple(slice(None) for _ in p.shape);q.copy_(p)
            elif name.endswith('ff.0.weight') or name.endswith('ff.0.bias'):
                idx=(slice(0,768),)+tuple(slice(None) for _ in p.shape[1:]);q[idx].copy_(p);expanded+=1
            elif name.endswith('ff.2.weight'):
                idx=(slice(None),slice(0,768));q.zero_();q[idx].copy_(p);expanded+=1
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
def end_batch(docs,rng):
    data=[]
    for i in range(8):
        s=rng.choice(docs)
        if i==7:
            start=max(0,len(s)-tc.CONTEXT-1)
        elif i==6 and len(s)>tc.CONTEXT+16:
            # Hard negative: complete-looking sentence near the true ending, but not EOS.
            lo=max(0,len(s)-tc.CONTEXT-128);hi=len(s)-tc.CONTEXT-2
            start=rng.randrange(lo,hi+1)
        else:start=rng.randrange(max(1,len(s)-tc.CONTEXT))
        a=list(s[start:start+tc.CONTEXT+1]);data.append(a+[tc.PAD]*(tc.CONTEXT+1-len(a)))
    a=torch.tensor(data,dtype=torch.long);return a[:,:-1],a[:,1:]
def calibrated_batch(docs,rng):
    # Alternate ordinary packed windows and explicit ending batches;
    # no positive-only oversampling of terminal boundaries.
    if rng.random()<.75:return rc.packed_batch(docs,rng)
    return end_batch(docs,rng)
@torch.no_grad()
def end_eval(m,docs):
    # Matched window lengths, one true EOS and one internal boundary
    # per eligible held-out document. Never choose thresholds on this set.
    import math
    m.eval();r=__import__('random').Random(230099);positive=[];negative=[]
    for s in docs:
        if len(s)<=193:continue
        assert s[-1]==tc.EOS
        k=r.randrange(96,len(s)-1)
        p=m(torch.tensor([list(s[-97:-1])]))[0,-1].log_softmax(-1)
        q=m(torch.tensor([list(s[k-96:k])]))[0,-1].log_softmax(-1)
        positive.append(float(p[tc.EOS]));negative.append(float(q[tc.EOS]))
    assert len(positive)>=200
    return {'documents':len(positive),'true_eos_nll':-sum(positive)/len(positive),'mean_eos_probability_at_end':sum(math.exp(v) for v in positive)/len(positive),'mean_eos_probability_internal':sum(math.exp(v) for v in negative)/len(negative),'matched_pair_order_correct':sum(a>b for a,b in zip(positive,negative)),'premature_eos_probability_over_half':sum(v>math.log(.5) for v in negative)}
def main():
    p=argparse.ArgumentParser()
    for n in ('parent','prefix','out','extension','ledger','tail','longtail','newtail','tail22','tail23','tail24','tail25','tail27','tail29'):p.add_argument(n,type=pathlib.Path)
    p.add_argument('--mode',choices=('wide',),required=True)
    p.add_argument('--steps',type=int,required=True)
    a=p.parse_args();assert a.steps>=2000 and a.steps%2000==0
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(170017);torch.use_deterministic_algorithms(True)
    tc.CONTEXT=96;tc.Model=Deep12 if a.mode=='deep-continue' else Wide
    stem='model';start_expected={'wide':444640,'ending':264640,'deep-continue':324640}[a.mode]
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(a.parent/n)==h
    m,o,r,start=tc.load_checkpoint(a.parent/f'{stem}-step{start_expected}.pt');assert start==start_expected
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/f'{stem}-fp32.safetensors')))
    parent_checks=checks(a.parent,m,o);rc.verify_quant(m,a.parent/f'{stem}-int8.safetensors')
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    sets=rc.validation(a.out.parent/'valid','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    freshset,meta=fresh(a.out.parent/'fresh',tok);pairs=order_pairs(freshset[1])
    base=rc.evaluate(m,sets);basefresh=tc.evaluate(m,*freshset);baseorder=order_eval(m,tok,pairs)
    basegen=diag.generations(m,tok,96);baseend=end_eval(m,freshset[0]);parent_selection=tc.evaluate(m,*sets[1]);m,o,migration=expand(m,o);tc.Model=Wide1536
    tc.save_checkpoint(a.out/'model-migrated.pt',m,o,r,start)
    docs,manifest=load(a.prefix,a.extension,a.ledger,tok,a.tail,a.longtail,a.newtail,a.tail22,a.tail23,a.tail24,a.tail25,a.tail27,a.tail29);tc.batch=calibrated_batch if a.mode=='ending' else rc.packed_batch
    # Report long-document behavior separately; model context is still 96.
    longset=tuple([x for x,s in zip(part,freshset[0]) if len(s)>768] for part in freshset)
    assert len(longset[0])>0
    longbase=tc.evaluate(m,*longset)
    x,xo,xr,_=tc.load_checkpoint(a.out/'model-migrated.pt');y,yo,yr,_=tc.load_checkpoint(a.out/'model-migrated.pt')
    tc.train(x,xo,docs,xr,8,'preflight-uninterrupted');tc.train(y,yo,docs,yr,4,'preflight-a')
    temp=a.out/'preflight.pt';tc.save_checkpoint(temp,y,yo,yr,start+4);y,yo,yr,_=tc.load_checkpoint(temp);tc.train(y,yo,docs,yr,4,'preflight-b');temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    del x,xo,xr,y,yo,yr
    print('F46_CAPACITY_PREFLIGHT passed',flush=True)
    stages=[];exposures=0;block=2000 if a.steps<=6000 else 6000
    assert a.steps%block==0
    for i in range(a.steps//block):
        lr=((.000025,.000018,.000012,.000008,.000005,.000003) if a.mode=='ending' else (.000025,.000018,.000012,.000008,.000005,.000003))[min(i,5)]
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,docs,r,block,'foundation46-'+a.mode+'-'+str(i+1));exposures+=tr['target_exposures'];step=start+(i+1)*block
        cp=a.out/f'model-step{step}.pt';tc.save_checkpoint(cp,m,o,r,step)
        ev=tc.evaluate(m,*sets[1]);stages.append({'step':step,'lr':lr,'training':tr,'selection':ev,'checkpoint':cp.name})
        print('F46_CAPACITY_STAGE',json.dumps(stages[-1]),flush=True)
    best=min(stages,key=lambda x:x['selection']['bits_per_utf8_byte'])
    m,o,r,step=tc.load_checkpoint(a.out/best['checkpoint'])
    final=rc.evaluate(m,sets);finalfresh=tc.evaluate(m,*freshset);finalorder=order_eval(m,tok,pairs);finalchecks=checks(a.out,m,o)
    x,xo,xr,_=tc.load_checkpoint(a.out/best['checkpoint']);y,yo,yr,_=tc.load_checkpoint(a.out/best['checkpoint'])
    tc.train(x,xo,docs,xr,8,'uninterrupted');tc.train(y,yo,docs,yr,4,'interrupted-a')
    temp=a.out/'recovery.pt';tc.save_checkpoint(temp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(temp);tc.train(y,yo,docs,yr,4,'interrupted-b');temp.unlink()
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'model-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'model-int8.safetensors');rc.verify_quant(m,a.out/'model-int8.safetensors')
    quant=rc.evaluate(qm,sets);qfresh=tc.evaluate(qm,*freshset)
    config={'vocab':1028,'context':96,'layers':2 if a.mode=='small' else 12 if a.mode=='deep-continue' else 8,'width':96,'heads':4,'ff':1536,'tied_embedding':True,'architecture':'Wide1536'}
    report={'mode':a.mode,'config':config,'parent_step':start,'parent_checks':parent_checks,'final_checks':finalchecks,'migration':migration,'actual_updates':a.steps,'additional_target_exposures':exposures,'selected_step':step,'selected_checkpoint':best['checkpoint'],'parent_selection':parent_selection,'selection_improves_parent':best['selection']['bits_per_utf8_byte']<parent_selection['bits_per_utf8_byte'],'migration_recovery_preflight':True,'corpus':manifest,'stages':stages,'baseline':base,'final_fp32':final,'final_int8_dequantized':quant,'fresh_holdout':meta,'baseline_fresh':basefresh,'final_fresh':finalfresh,'int8_fresh':qfresh,'baseline_order':baseorder,'final_order':finalorder,'baseline_end':baseend,'final_end':end_eval(m,freshset[0]),'int8_end':end_eval(qm,freshset[0]),'sampling_policy':'75% ordinary packed batches; 25% explicit ending/near-ending batches' if a.mode=='ending' else 'ordinary packed causal windows','long_document_baseline':longbase,'long_document_final':tc.evaluate(m,*longset),'long_document_int8':tc.evaluate(qm,*longset),'context_limit':96,'baseline_generation':basegen,'final_generation':diag.generations(m,tok,96),'final_diagnostics':diag.evaluate(m,tok,96),'recovery_bit_exact':True,'promotion':'blocked','historical_admission':0}
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('F46_CAPACITY_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','fresh_holdout','baseline_order','final_order','baseline_generation','final_generation','final_diagnostics')}|{'order_baseline':baseorder['correct'],'order_final':finalorder['correct'],'generation':report['final_generation']['metrics']}),flush=True)
if __name__=='__main__':main()
