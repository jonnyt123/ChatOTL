"""Independent current checkpoint and expanded corpus audit."""
import argparse,json,pathlib,sys
import torch
from safetensors.torch import load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation19'))
sys.path.insert(0,str(ROOT/'foundation18'))
sys.path.insert(0,str(ROOT/'foundation17'))
import memory2048, memory1536, wide768, span, train as prior
from corpus20 import load
from fresh20 import fresh
from verify_models import checks
rc=memory2048.rc;tc=rc.tc
def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(200020);torch.use_deterministic_algorithms(True)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    docs,manifest=load(a.inputs/'foundation13/corpus-output',a.inputs/'foundation14/corpus-output',a.inputs/'foundation14/ledger-output',tok,a.inputs/'foundation16/tail-output',a.inputs/'foundation19/long-tail-output');del docs
    fset,meta=fresh(a.out.parent/'fresh',tok)
    specs=[('small',prior.Base,96,366640,'model','foundation19/small-output'),('wide768',wide768.Memory768,768,140640,'memory','foundation19/wide768-output'),('span',span.Span,96,138640,'span','foundation19/span-output'),('long1536',memory1536.Memory1536,1536,241640,'memory','foundation19/long-output'),('long2048',memory2048.Memory2048,2048,244640,'memory','foundation20/memory2048-output')]
    results={}
    for name,cls,ctx,step,stem,path in specs:
        root=a.inputs/path
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
        tc.Model=cls;tc.CONTEXT=ctx;m,o,r,s=tc.load_checkpoint(root/f'{stem}-step{step}.pt');assert s==step
        assert tc.state_equal(m.state_dict(),load_file(str(root/f'{stem}-fp32.safetensors')))
        verified=checks(root,m,o);qm=rc.verify_quant(m,root/f'{stem}-int8.safetensors')
        b=json.loads((root/'benchmark.json').read_text());assert b['recovery_bit_exact']
        if name=='long2048':
            tc.Model=memory1536.Memory1536;tc.CONTEXT=1536
            parent,po,_,_=tc.load_checkpoint(a.inputs/'foundation19/long-output/memory-step241640.pt')
            dst=dict(m.named_parameters())
            for k,v in parent.named_parameters():assert torch.equal(v,dst[k]) and tc.state_equal(po.state[v],o.state[dst[k]])
            verified['frozen_1536_parent_independently_exact']=True
            g=torch.Generator().manual_seed(200020)
            for n in (96,192,384,768,1536):
                x=torch.randint(0,1028,(2,n),generator=g);assert torch.equal(parent(x),m(x))
            tc.Model=cls;tc.CONTEXT=ctx
        tc.CONTEXT=96;fp=tc.evaluate(m,*fset);quant=tc.evaluate(qm,*fset)
        results[name]={'step':s,'checks':verified,'fresh_fp32':fp,'fresh_int8_dequantized':quant,'recovery_report_passed':True}
        print('F20_VERIFIED',name,json.dumps(results[name]),flush=True)
    report={'corpus':manifest,'fresh_holdout':meta,'results':results,'promotion':'blocked'}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(rc.digest(a.out/'benchmark.json')+'  benchmark.json\n')
if __name__=='__main__':main()
