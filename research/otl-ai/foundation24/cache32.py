"""Batched per-token symmetric activation INT8 matmul, avoiding per-token Python dispatch."""
import copy,json,pathlib,sys,time,math
import torch
from torch import nn
from safetensors.torch import load_file
from cache30 import parity,bench,quant,Wide,rc,tc
class IntLinear(nn.Module):
    def __init__(self,linear):
        super().__init__()
        w=linear.weight().detach()
        assert w.qscheme() in (torch.per_channel_affine,torch.per_channel_symmetric)
        assert not w.q_per_channel_zero_points().count_nonzero()
        self.register_buffer('weight_int8',w.int_repr().t().contiguous())
        self.register_buffer('weight_scale',w.q_per_channel_scales().float())
        self.register_buffer('bias',linear.bias().detach().clone())
    def forward(self,x):
        shape=x.shape;flat=x.reshape(-1,shape[-1])
        scale=flat.abs().amax(1,keepdim=True).clamp_min(1e-8)/127
        a=(flat/scale).round().clamp(-127,127).to(torch.int8).contiguous()
        # Pad row count for native GEMM backends with tile constraints.
        n=a.shape[0];pad=(-n)%8
        if pad:a=torch.cat((a,a.new_zeros((pad,a.shape[1]))),0)
        acc=torch._int_mm(a,self.weight_int8)[:n]
        return (acc.float()*scale*self.weight_scale+self.bias).reshape(*shape[:-1],-1)
def convert(q):
    m=copy.deepcopy(q)
    for b in m.blocks:
        for j in (0,2):b.ff[j]=IntLinear(b.ff[j])
    return m
@torch.no_grad()
def reference_test(m):
    n=0
    for block in m.blocks:
        for layer in (block.ff[0],block.ff[2]):
            x=torch.randn(13,layer.weight_int8.shape[0])
            scale=x.abs().amax(1,keepdim=True).clamp_min(1e-8)/127
            a=(x/scale).round().clamp(-127,127).to(torch.int64)
            expected=(a@layer.weight_int8.to(torch.int64)).float()*scale*layer.weight_scale+layer.bias
            assert torch.equal(layer(x),expected)
            n+=1
    return n
@torch.no_grad()
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(320081);torch.set_num_threads(1);torch.backends.quantized.engine='x86';tc.CONTEXT=96;tc.Model=Wide
    d=root/'foundation30/wide-output'
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(d/n)==h
    m,o,r,step=tc.load_checkpoint(d/'model-step324640.pt');assert step==324640
    assert tc.state_equal(m.state_dict(),load_file(str(d/'model-fp32.safetensors')));m.eval()
    q,_=quant(m,'ff');q.eval()
    # Explicitly test CPU support. Never label a floating-point fallback as integer GEMM.
    try:
        smoke=torch._int_mm(torch.ones((8,96),dtype=torch.int8),torch.ones((96,768),dtype=torch.int8))
    except (RuntimeError,NotImplementedError) as e:
        report={'supported':False,'reason':str(e),'promotion':'blocked'}
    else:
        assert smoke.dtype==torch.int32 and (smoke==96).all()
        batched=convert(q).eval();n=reference_test(batched)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            batched(torch.randint(0,200,(1,16)))
        ops=[e.key for e in prof.key_averages() if '_int_mm' in e.key];assert ops
        cases=[]
        for threads in (1,2):
            torch.set_num_threads(threads)
            for length in (16,64,90):
                prompt=torch.randint(0,200,(1,length));steps=24
                cases.append({'threads':threads,'prompt_tokens':length,'fp32_parity':parity(m,prompt,steps),'dynamic_parity':parity(q,prompt,steps),'batched_parity':parity(batched,prompt,steps),'cached':{k:bench(v,prompt,steps,'cache') for k,v in (('fp32',m),('dynamic',q),('batched',batched))}})
        file=out/'wide-batched-int8.pt';torch.save(batched.state_dict(),file)
        restored=convert(q).eval();restored.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        x=torch.randint(0,200,(1,16));assert torch.equal(batched(x),restored(x))
        report={'supported':True,'step':step,'native_ops':ops,'integer_reference_layers':n,'cases':cases,'scope':'symmetric per-token activation and per-output-channel weight scales; int8 GEMM with int32 accumulation; not production qualified','promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F32_CACHE_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
