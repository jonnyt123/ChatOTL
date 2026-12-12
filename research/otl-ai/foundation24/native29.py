"""Actual native dynamic INT8 CPU qualification, not storage dequantization.
PyTorch quantized::linear_dynamic executes int8 linear kernels; embeddings,
LayerNorm, attention, activations and tied output projection remain FP32.
Experimental backend-specific inference package, no Apple/production claim."""
import argparse,copy,json,pathlib,statistics,sys,time
import torch
from torch import nn
from safetensors.torch import load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation20'));sys.path.insert(0,str(ROOT/'foundation17'))
import scale
sys.path.insert(0,str(ROOT/'foundation25'))
from train29 import Wide,Deep12
from fresh29 import fresh
rc=scale.rc;tc=rc.tc
def quant(m,mode):
    from torch.ao.quantization import quantize_dynamic,per_channel_dynamic_qconfig
    spec={nn.Linear:per_channel_dynamic_qconfig} if mode=='all' else {n:per_channel_dynamic_qconfig for n,v in m.named_modules() if isinstance(v,nn.Linear) and '.ff.' in n}
    q=quantize_dynamic(m,spec,inplace=False)
    layers=[(n,v) for n,v in q.named_modules() if isinstance(v,torch.ao.nn.quantized.dynamic.Linear)]
    assert layers and all(v.weight().dtype==torch.qint8 for _,v in layers)
    return q,layers
@torch.no_grad()
def timing(m,x):
    m.eval()
    for _ in range(8):m(x)
    times=[]
    for _ in range(7):
        a=time.perf_counter()
        for _ in range(20):m(x)
        times.append((time.perf_counter()-a)*1000/20)
    return {'median_ms':statistics.median(times),'min_ms':min(times),'samples_ms':times}
@torch.no_grad()
def decode(m,prompt,steps=24):
    x=prompt.clone();generated=[]
    for _ in range(steps):
        logits=m(x[:,-96:])[:,-1].clone()
        logits[:,[tc.PAD,tc.BOS,tc.SEP]]=-torch.inf
        token=logits.argmax(-1,keepdim=True)
        generated.append(int(token.item()));x=torch.cat((x,token),1)
    return generated
@torch.no_grad()
def decode_perf(m,prompt):
    decode(m,prompt);samples=[];outputs=[]
    for _ in range(5):
        t=time.perf_counter();outputs.append(decode(m,prompt));samples.append(time.perf_counter()-t)
    assert all(x==outputs[0] for x in outputs)
    return {'seconds':samples,'median_tokens_per_second':24/statistics.median(samples),'tokens':outputs[0]}
def main():
    p=argparse.ArgumentParser()
    for n in ('inputs','out'):p.add_argument(n,type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(240081);torch.use_deterministic_algorithms(True)
    engines=torch.backends.quantized.supported_engines
    assert 'x86' in engines or 'fbgemm' in engines
    torch.backends.quantized.engine='x86' if 'x86' in engines else 'fbgemm'
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    fset,meta=fresh(a.out.parent/'fresh',tok);results={}
    specs=[('ordinary-wide-ff',Wide,276640,'model','foundation28/wide-output','ff'),('ordinary-wide-all',Wide,276640,'model','foundation28/wide-output','all'),('ending-wide-ff',Wide,264640,'model','foundation27/ending-output','ff'),('deep12-ff',Deep12,264640,'model','foundation28/migrate-output','ff'),('scale-ff',scale.WideFF,198640,'wideff','foundation28/scale-output','ff')]
    for name,cls,step,stem,path,mode in specs:
        root=a.inputs/path
        for l in (root/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(root/n)==h
        tc.Model=cls;tc.CONTEXT=96;m,o,r,s=tc.load_checkpoint(root/f'{stem}-step{step}.pt');assert s==step
        assert tc.state_equal(m.state_dict(),load_file(str(root/f'{stem}-fp32.safetensors')))
        q,layers=quant(m.eval(),mode);x=torch.randint(0,1028,(2,96));q.eval()
        with torch.no_grad():
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:q(x)
            ops=[e.key for e in prof.key_averages() if 'quantized::linear_dynamic' in e.key]
            assert ops, 'native quantized kernel not observed'
            expected=q(x)
        file=a.out/f'{name}-native-int8.pt'
        torch.save(q.state_dict(),file)
        freshq,_=quant(cls(1028).eval(),mode)
        freshq.load_state_dict(torch.load(file,map_location='cpu',weights_only=True));freshq.eval()
        with torch.no_grad():assert torch.equal(expected,freshq(x))
        fp=tc.evaluate(m,*fset);qe=tc.evaluate(q,*fset)
        times={}
        for b in (1,16):
            xx=torch.randint(0,1028,(b,96))
            times[str(b)]={'fp32':timing(m,xx),'native_int8':timing(q,xx)}
        autoreg={}
        prompt=torch.tensor([([tc.BOS]+tok.encode('Once upon a time, a girl found a small box in the garden.'))[-96:]])
        for threads in (1,2,4):
            torch.set_num_threads(threads)
            fp_run=decode_perf(m,prompt);q_run=decode_perf(q,prompt)
            autoreg[str(threads)]={'fp32':fp_run,'native_int8':q_run,'speedup':q_run['median_tokens_per_second']/fp_run['median_tokens_per_second'],'token_agreement':sum(a==b for a,b in zip(fp_run['tokens'],q_run['tokens']))/24}
        torch.set_num_threads(4)
        results[name]={'autoregressive':autoreg,'step':step,'quantization_scope':mode,'fp32':fp,'native_int8':qe,'int8_linear_layers':len(layers),'int8_linear_weight_elements':sum(v.weight().numel() for _,v in layers),'profiler_ops':ops,'native_state_reload_bit_exact':True,'latency':times,'state_bytes':file.stat().st_size,'fp32_storage_bytes':(root/f'{stem}-fp32.safetensors').stat().st_size,'scope':'native dynamic INT8 linear kernels; mixed precision model'}
        print('F29_NATIVE_INT8',name,json.dumps(results[name]),flush=True)
    report={'torch':torch.__version__,'engine':torch.backends.quantized.engine,'threads':torch.get_num_threads(),'fresh_holdout':meta,'results':results,'promotion':'blocked','platform':'x86 CPU; not Apple Metal or native full-int8 attention'}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
if __name__=='__main__':main()
