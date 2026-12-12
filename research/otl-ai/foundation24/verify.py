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
sys.path.insert(0,str(ROOT/'foundation21'))
sys.path.insert(0,str(ROOT/'foundation22'))
import response_continue as response,wide_memory
import importlib.util
spec=importlib.util.spec_from_file_location('gate22_exact',ROOT/'foundation22/gate.py')
gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
assert gate.Gate(1028).suff_match[0].in_features==386
from fresh24 import fresh
sys.path.insert(0,str(ROOT/'foundation23'))
from corpus23 import load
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
    torch.set_num_threads(4);torch.manual_seed(230021);torch.use_deterministic_algorithms(True)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    docs,manifest=load(a.inputs/'foundation13/corpus-output',a.inputs/'foundation14/corpus-output',a.inputs/'foundation14/ledger-output',tok,a.inputs/'foundation16/tail-output',a.inputs/'foundation19/long-tail-output',a.inputs/'foundation21/corpus-output',a.inputs/'foundation22/corpus-output',a.inputs/'foundation23/corpus-output')
    fset,meta=fresh(a.out.parent/'fresh',tok);pairs=order_pairs(fset[1]);results={}
    specs=[('small',Base,96,372640,'model','foundation23/small-output'),('wide',scale.prior.Wide,96,228640,'model','foundation22/wide-output'),('deep12',Deep12,96,192640,'model','foundation22/deep12-output'),('ending',scale.prior.Wide,96,216640,'model','foundation23/wide-output'),('scale',scale.WideFF,96,174640,'wideff','foundation22/scale-output'),('response',response.Response,96,150640,'response','foundation22/response-output'),('response_aligned',response.Response,96,156640,'response','foundation23/response-output'),('gate',gate.Gate,96,141640,'gate','foundation22/gate-output'),('memory',wide_memory.Memory192,192,207640,'memory','foundation22/wide-memory-output')]
    for name,cls,ctx,step,stem,path in specs:
        root=a.inputs/path;m,o,r,qm,checked=materialize(root,cls,ctx,step,stem)
        if name in ('response','response_aligned','gate','memory'):
            if name=='memory':
                parent_cls=scale.prior.Wide;parent_ctx=96;parent_path=a.inputs/'foundation21/wide-output/model-step204640.pt'
            else:
                parent_cls=span.Span;parent_ctx=96;parent_path=a.inputs/'foundation19/span-output/span-step138640.pt'
            tc.Model=parent_cls;tc.CONTEXT=parent_ctx
            parent,po,_,_=tc.load_checkpoint(parent_path)
            d=dict(m.named_parameters())
            for k,v in parent.named_parameters():assert torch.equal(v,d[k]) and tc.state_equal(po.state[v],o.state[d[k]])
            checked['frozen_parent_independently_exact']=True
            g=torch.Generator().manual_seed(220021)
            with torch.no_grad():
                for n in (1,32,96):
                    x=torch.randint(0,1028,(2,n),generator=g);assert torch.equal(parent(x),m(x))
        if name=='small':
            tc.Model=cls;tc.CONTEXT=96;tc.batch=rc.packed_batch
            x,xo,xr,_=tc.load_checkpoint(root/f'{stem}-step{step}.pt');y,yo,yr,_=tc.load_checkpoint(root/f'{stem}-step{step}.pt')
            tc.train(x,xo,docs,xr,8,'audit-uninterrupted');tc.train(y,yo,docs,yr,4,'audit-interrupted-a')
            tmp=a.out/'recovery.pt';tc.save_checkpoint(tmp,y,yo,yr,step+4);y,yo,yr,_=tc.load_checkpoint(tmp);tc.train(y,yo,docs,yr,4,'audit-interrupted-b');tmp.unlink()
            assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
            checked['independent_recovery_bit_exact']=True
        tc.Model=cls;tc.CONTEXT=96;fp=tc.evaluate(m,*fset);quant=tc.evaluate(qm,*fset)
        order=order_eval(m,tok,pairs)
        if name in ('wide','ending','deep12','scale'):
            sys.path.insert(0,str(ROOT/'foundation23'))
            from ending import end_eval
            checked['ending_metrics']=end_eval(m,fset[0])
        if name=='response':
            prev=json.loads((root/'benchmark.json').read_text());cases=prev['tests']['fresh_fact_pairs']['cases'];rows=[{'prompt':r['prompt'],'answer':r['answer'],'kind':r['kind']} for r in cases];new=response.assess(m,tok,rows);assert [r['prediction'] for r in new['cases']]==[r['prediction'] for r in cases];checked['fact_pair_reexecution']={'exact':new['exact'],'total':len(rows),'both_answers_correct':sum(new['cases'][i]['exact'] and new['cases'][i+1]['exact'] for i in range(0,len(rows),2)),'pairs':len(rows)//2}
        if name=='wide':
            from torch.ao.quantization import quantize_dynamic,per_channel_dynamic_qconfig
            from torch import nn
            nr=a.inputs/'foundation22/native-int8-output'
            for line in (nr/'SHA256SUMS').read_text().splitlines():
                h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(nr/n)==h
            torch.backends.quantized.engine='x86';spec={n:per_channel_dynamic_qconfig for n,v in m.named_modules() if isinstance(v,nn.Linear) and '.ff.' in n}
            tc.Model=cls;tc.CONTEXT=96
            old,_,_,_=tc.load_checkpoint(a.inputs/'foundation21/wide-output/model-step204640.pt')
            q=quantize_dynamic(old.eval(),spec,inplace=False);reload=quantize_dynamic(cls(1028).eval(),spec,inplace=False);reload.load_state_dict(torch.load(nr/'wide-ff-native-int8.pt',map_location='cpu',weights_only=True));xx=torch.randint(0,1028,(2,96))
            with torch.no_grad():
                assert torch.equal(q(xx),reload(xx))
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:reload(xx)
            assert any('quantized::linear_dynamic' in v.key for v in prof.key_averages());checked['native_int8_independent_reload']=True;checked['native_fresh_step204640']=tc.evaluate(reload,*fset)
        results[name]={'step':step,'checks':checked,'fresh_fp32':fp,'fresh_int8_dequantized':quant,'story_order':order,'recovery_report_passed':True}
        print('F24_VERIFIED',name,json.dumps({**results[name],'story_order':order['correct']}),flush=True)
    report={'corpus':manifest,'fresh_holdout':meta,'results':results,'promotion':'blocked'}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(rc.digest(a.out/'benchmark.json')+'  benchmark.json\n')
if __name__=='__main__':main()
