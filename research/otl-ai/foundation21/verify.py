"""Reverify recovered Foundation20 binaries and actual migration regions.
Reexecute interrupted recovery on the scaled model on the four-part corpus."""
import argparse,json,pathlib,sys
import torch
from safetensors.torch import load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation20'))
sys.path.insert(0,str(ROOT/'foundation19'))
sys.path.insert(0,str(ROOT/'foundation17'))
import scale,memory1536,span,tagged
from train import Deep12,Base
from corpus20 import load
from fresh21 import fresh
from verify_models import checks,order_pairs,order_eval
rc=scale.rc;tc=rc.tc
def materialize(root,cls,ctx,step,stem):
    for l in (root/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
    tc.Model=cls;tc.CONTEXT=ctx;m,o,r,s=tc.load_checkpoint(root/f'{stem}-step{step}.pt');assert s==step
    assert tc.state_equal(m.state_dict(),load_file(str(root/f'{stem}-fp32.safetensors')))
    checked=checks(root,m,o);qm=rc.verify_quant(m,root/f'{stem}-int8.safetensors')
    b=json.loads((root/'benchmark.json').read_text());assert b['recovery_bit_exact']
    return m,o,r,qm,checked
def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(210021);torch.use_deterministic_algorithms(True)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    docs,manifest=load(a.inputs/'foundation13/corpus-output',a.inputs/'foundation14/corpus-output',a.inputs/'foundation14/ledger-output',tok,a.inputs/'foundation16/tail-output',a.inputs/'foundation19/long-tail-output')
    fset,meta=fresh(a.out.parent/'fresh',tok);pairs=order_pairs(fset[1]);results={}
    specs=[('deep12',Deep12,96,144640,'model','foundation19/deep12-output'),('small',Base,96,390640,'model','foundation20/small-output'),('scale',scale.WideFF,96,126640,'wideff','foundation20/scale-output'),('memory1536',memory1536.Memory1536,1536,247640,'memory','foundation20/memory1536-output'),('abstain',span.Span,96,141640,'span','foundation20/abstain-output'),('contrast',tagged.Tagged,96,105640,'tagged','foundation20/contrast-output')]
    for name,cls,ctx,step,stem,path in specs:
        root=a.inputs/path;m,o,r,qm,checked=materialize(root,cls,ctx,step,stem)
        if name=='scale':
            tc.Model=Deep12;tc.CONTEXT=96
            parent,po,_,_=tc.load_checkpoint(a.inputs/'foundation18/deep12-output/model-step120640.pt')
            tc.Model=cls;mig,mo,_,ms=tc.load_checkpoint(root/'wideff-migrated.pt');assert ms==120640
            d=dict(mig.named_parameters());expanded=0
            for k,v in parent.named_parameters():
                q=d[k]
                if v.shape==q.shape:idx=tuple(slice(None) for _ in v.shape)
                elif k.endswith(('ff.0.weight','ff.0.bias')):idx=(slice(0,768),)+tuple(slice(None) for _ in v.shape[1:]);expanded+=1
                elif k.endswith('ff.2.weight'):idx=(slice(None),slice(0,768));expanded+=1;assert not q[:,768:].count_nonzero()
                else:raise ValueError(k)
                assert torch.equal(v,q[idx])
                for sk,sv in po.state[v].items():
                    mv=mo.state[q][sk]
                    if torch.is_tensor(sv) and sv.shape==v.shape and v.shape!=q.shape:
                        assert torch.equal(sv,mv[idx]) and mv.count_nonzero()==sv.count_nonzero()
                    else:assert tc.state_equal(sv,mv)
            assert expanded==36
            g=torch.Generator().manual_seed(210021);parent.eval();mig.eval()
            with torch.no_grad():
                delta=max(float((parent(x)-mig(x)).abs().max()) for x in [torch.randint(0,1028,(4,n),generator=g) for n in (1,32,96)])
            assert delta<1e-4;checked['migration_independently_verified']={'expanded_tensors':expanded,'logit_delta':delta}
            tc.batch=rc.packed_batch
            x,xo,xr,_=tc.load_checkpoint(root/f'{stem}-step{step}.pt');y,yo,yr,_=tc.load_checkpoint(root/f'{stem}-step{step}.pt')
            tc.train(x,xo,docs,xr,8,'audit-uninterrupted');tc.train(y,yo,docs,yr,4,'audit-interrupted-a')
            tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);tc.train(y,yo,docs,yr,4,'audit-interrupted-b');tmp.unlink()
            assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
            checked['independent_recovery_bit_exact']=True
        tc.Model=cls;tc.CONTEXT=96;fp=tc.evaluate(m,*fset);quant=tc.evaluate(qm,*fset)
        order=order_eval(m,tok,pairs)
        results[name]={'step':step,'checks':checked,'fresh_fp32':fp,'fresh_int8_dequantized':quant,'story_order':order,'recovery_report_passed':True}
        print('F21_VERIFIED',name,json.dumps({**results[name],'story_order':order['correct']}),flush=True)
    report={'corpus':manifest,'fresh_holdout':meta,'results':results,'promotion':'blocked'}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(rc.digest(a.out/'benchmark.json')+'  benchmark.json\n')
if __name__=='__main__':main()
