"""Preallocated FP32 KV-cache experiment on the newest wide checkpoint.
No quantization fallback; separately measure native dynamic INT8 controls.
"""
import json,pathlib,sys,time,statistics
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from cache30 import Cache,Wide,quant,rc,tc
class FixedCache(Cache):
    def __init__(self,m,limit=96):
        super().__init__(m,limit);self.n=0;self.ids=None
    @torch.no_grad()
    def prefill(self,x):
        x=x[:,-self.limit:];B,T=x.shape;self.n=T
        if self.ids is None or self.ids.shape[0]!=B:
            self.ids=torch.empty((B,self.limit),dtype=x.dtype,device=x.device);self.kv=[]
        self.ids[:,:T].copy_(x)
        h=self.m.embed(x)+self.m.pos.weight[:T]
        for i,b in enumerate(self.m.blocks):
            D=h.shape[-1]
            q,k,v=b.qkv(b.n1(h)).view(B,T,3,4,D//4).permute(2,0,3,1,4).unbind(0)
            if i==len(self.kv):
                self.kv.append((k.new_empty((B,4,self.limit,D//4)),v.new_empty((B,4,self.limit,D//4))))
            kb,vb=self.kv[i];kb[:,:,:T].copy_(k);vb[:,:,:T].copy_(v)
            h=h+b.proj(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).contiguous().view(B,T,D))
            h=h+b.ff(b.n2(h))
        return F.linear(self.m.norm(h[:,-1]),self.m.embed.weight)
    @torch.no_grad()
    def append(self,token):
        if self.n>=self.limit:return self.prefill(torch.cat((self.ids[:,1:],token),1))
        pos=self.n;self.n+=1;self.ids[:,pos:pos+1].copy_(token)
        h=self.m.embed(token)+self.m.pos.weight[pos:pos+1]
        for i,b in enumerate(self.m.blocks):
            B,T,D=h.shape
            q,k,v=b.qkv(b.n1(h)).view(B,T,3,4,D//4).permute(2,0,3,1,4).unbind(0)
            kb,vb=self.kv[i];kb[:,:,pos:pos+1].copy_(k);vb[:,:,pos:pos+1].copy_(v)
            h=h+b.proj(F.scaled_dot_product_attention(q,kb[:,:,:self.n],vb[:,:,:self.n],is_causal=False).transpose(1,2).contiguous().view(B,T,D))
            h=h+b.ff(b.n2(h))
        return F.linear(self.m.norm(h[:,0]),self.m.embed.weight)
@torch.no_grad()
def generate(m,cls,prompt,steps):
    cache=cls(m);z=cache.prefill(prompt);out=[]
    for i in range(steps):
        z=z.clone();z[:,[tc.PAD,tc.BOS,tc.SEP]]=-torch.inf
        token=z.argmax(-1,keepdim=True);out.append(int(token.item()))
        if i+1<steps:z=cache.append(token)
    return out
@torch.no_grad()
def compare(m,prompt,steps):
    x=prompt.clone();a=Cache(m);b=FixedCache(m);za=a.prefill(x);zb=b.prefill(x)
    delta=0.;agree=0;full_delta=0.
    for i in range(steps):
        expected=m(x[:,-96:])[:,-1]
        delta=max(delta,float((za-zb).abs().max()))
        full_delta=max(full_delta,float((expected-zb).abs().max()))
        agree+=int(expected.argmax(-1).item()==zb.argmax(-1).item())
        token=expected.argmax(-1,keepdim=True);x=torch.cat((x,token),1)
        za=a.append(token);zb=b.append(token)
    return {'existing_cache_max_delta':delta,'full_forward_max_delta':full_delta,'full_forward_argmax_agreement':agree/steps}
def benchmark(m,prompt,steps):
    results={};expected={}
    # Interleave cases to reduce time-dependent runner bias.
    for cls in (Cache,FixedCache):
        expected[cls.__name__]=generate(m,cls,prompt,steps);results[cls.__name__]=[]
    for i in range(7):
        for cls in ((Cache,FixedCache) if i%2==0 else (FixedCache,Cache)):
            start=time.perf_counter();actual=generate(m,cls,prompt,steps);elapsed=time.perf_counter()-start
            assert actual==expected[cls.__name__];results[cls.__name__].append(elapsed)
    return {'tokens_per_second':{k:steps/statistics.median(v) for k,v in results.items()},'seconds':results,'generated_exact':expected['Cache']==expected['FixedCache']}
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(330081);torch.set_num_threads(1);torch.backends.quantized.engine='x86';tc.CONTEXT=96;tc.Model=Wide
    d=root/'foundation31/wide-output'
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(d/n)==h
    m,o,r,step=tc.load_checkpoint(d/'model-step348640.pt');assert step==348640
    assert tc.state_equal(m.state_dict(),load_file(str(d/'model-fp32.safetensors')));m.eval()
    q,_=quant(m,'ff');q.eval();results=[]
    for threads in (1,2,4):
        torch.set_num_threads(threads)
        for length in (16,64,90):
            prompt=torch.randint(0,200,(1,length));steps=24
            a=compare(m,prompt,steps);b=compare(q,prompt,steps)
            assert a['full_forward_max_delta']<2e-4 and a['full_forward_argmax_agreement']==1,a
            results.append({'threads':threads,'prompt_tokens':length,'fp32_parity':a,'native_int8_parity':b,'fp32':benchmark(m,prompt,steps),'native_int8':benchmark(q,prompt,steps)})
    report={'step':step,'cases':results,'scope':'preallocated cache storage; exact absolute-position rollover still rebuilds; no production qualification','promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
    print('F33_CACHE_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
