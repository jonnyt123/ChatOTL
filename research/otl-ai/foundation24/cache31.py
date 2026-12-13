"""Compare sequence-invariant per-row dynamic native INT8 with the original dynamic kernel."""
import json,pathlib,sys,time,statistics,copy
import torch
from torch import nn
from safetensors.torch import load_file
from cache30 import Cache,generate,bench,parity,quant,Wide,rc,tc
class Rowwise(nn.Module):
    def __init__(self,linear):
        super().__init__();self.linear=linear
    def forward(self,x):
        # Native dynamic quantization chooses activation range for each call.
        # Independent token rows give identical activation populations during
        # prefill and incremental decoding, at the cost of additional dispatch.
        flat=x.reshape(-1,x.shape[-1])
        out=torch.cat([self.linear(v.unsqueeze(0)) for v in flat.unbind(0)],0)
        return out.reshape(*x.shape[:-1],out.shape[-1])
def rowwise(m):
    m=copy.deepcopy(m)
    for b in m.blocks:
        for i in (0,2):
            assert isinstance(b.ff[i],torch.ao.nn.quantized.dynamic.Linear)
            b.ff[i]=Rowwise(b.ff[i])
    return m
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(310080);torch.set_num_threads(1);torch.backends.quantized.engine='x86';tc.CONTEXT=96;tc.Model=Wide
    d=root/'foundation30/wide-output'
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(d/n)==h
    m,o,r,step=tc.load_checkpoint(d/'model-step324640.pt');assert step==324640
    assert tc.state_equal(m.state_dict(),load_file(str(d/'model-fp32.safetensors')));m.eval()
    q,_=quant(m,'ff');q.eval();stable=rowwise(q).eval()
    results=[]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        stable(torch.randint(0,200,(1,16)))
    ops=[e.key for e in prof.key_averages() if 'quantized::linear_dynamic' in e.key];assert ops
    for threads in (1,2):
        torch.set_num_threads(threads)
        for n in (16,64,90):
            prompt=torch.randint(0,200,(1,n));steps=24
            a=parity(m,prompt,steps);b=parity(q,prompt,steps);c=parity(stable,prompt,steps)
            modes={'fp32':bench(m,prompt,steps,'cache'),'dynamic':bench(q,prompt,steps,'cache'),'rowwise':bench(stable,prompt,steps,'cache')}
            results.append({'threads':threads,'prompt_tokens':n,'fp32_parity':a,'dynamic_parity':b,'rowwise_parity':c,'cached':modes,'rowwise_logit_delta_improved':c['max_logit_delta']<b['max_logit_delta']})
    file=out/'wide-rowwise-native-int8.pt';torch.save(stable.state_dict(),file)
    restored,_=quant(Wide(1028).eval(),'ff');restored=rowwise(restored).eval();restored.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    x=torch.randint(0,200,(1,16));assert torch.equal(stable(x),restored(x))
    report={'step':step,'native_ops':ops,'cases':results,'scope':'per-token native activation quantization; evaluate parity and dispatch overhead; not a production qualification','promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F31_CACHE_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
