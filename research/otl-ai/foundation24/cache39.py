"""Cache-aware native INT8 experiment. Rebuild on rolling absolute-position overflow."""
import argparse,json,pathlib,statistics,time,sys
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from native29 import quant,Wide,Deep12,scale,rc,tc,ROOT
from fresh30 import fresh
class Cache:
    def __init__(self,m,limit=96):
        self.m=m;self.limit=limit;self.ids=None;self.kv=[]
    @torch.no_grad()
    def prefill(self,x):
        self.ids=x[:,-self.limit:].clone();self.kv=[]
        h=self.m.embed(self.ids)+self.m.pos(torch.arange(self.ids.shape[1]))
        for b in self.m.blocks:
            B,T,D=h.shape
            q,k,v=b.qkv(b.n1(h)).view(B,T,3,4,D//4).permute(2,0,3,1,4).unbind(0)
            self.kv.append((k,v))
            h=h+b.proj(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).contiguous().view(B,T,D))
            h=h+b.ff(b.n2(h))
        return F.linear(self.m.norm(h[:,-1:]),self.m.embed.weight)[:,0]
    @torch.no_grad()
    def append(self,token):
        if self.ids.shape[1]>=self.limit:
            return self.prefill(torch.cat((self.ids,token),1))
        pos=self.ids.shape[1];self.ids=torch.cat((self.ids,token),1)
        h=self.m.embed(token)+self.m.pos(torch.tensor([pos]))
        for i,b in enumerate(self.m.blocks):
            B,T,D=h.shape
            q,k,v=b.qkv(b.n1(h)).view(B,T,3,4,D//4).permute(2,0,3,1,4).unbind(0)
            oldk,oldv=self.kv[i];k=torch.cat((oldk,k),2);v=torch.cat((oldv,v),2);self.kv[i]=(k,v)
            h=h+b.proj(F.scaled_dot_product_attention(q,k,v,is_causal=False).transpose(1,2).contiguous().view(B,T,D))
            h=h+b.ff(b.n2(h))
        return F.linear(self.m.norm(h[:,0]),self.m.embed.weight)
@torch.no_grad()
def full(m,x):
    h=m.embed(x)+m.pos(torch.arange(x.shape[1]));h=m.blocks(h)
    return F.linear(m.norm(h[:,-1]),m.embed.weight)
@torch.no_grad()
def generate(m,prompt,steps,mode):
    x=prompt.clone();out=[];cache=Cache(m);z=cache.prefill(x) if mode=='cache' else None
    for i in range(steps):
        if mode=='original':z=m(x[:,-96:])[:,-1]
        elif mode=='last':z=full(m,x[:,-96:])
        z=z.clone();z[:,[tc.PAD,tc.BOS,tc.SEP]]=-torch.inf
        tok=z.argmax(-1,keepdim=True);out.append(int(tok.item()))
        x=torch.cat((x,tok),1)
        if mode=='cache' and i+1<steps:z=cache.append(tok)
    return out
@torch.no_grad()
def parity(m,prompt,steps):
    x=prompt.clone();cache=Cache(m);z=cache.prefill(x);delta=0;argmax=0
    for i in range(steps):
        expected=m(x[:,-96:])[:,-1]
        delta=max(delta,float((z-expected).abs().max()))
        argmax+=int(z.argmax(-1).item()==expected.argmax(-1).item())
        token=expected.argmax(-1,keepdim=True)
        x=torch.cat((x,token),1);z=cache.append(token)
    return {'max_logit_delta':delta,'teacher_forced_argmax_agreement':argmax/steps}
def bench(m,prompt,steps,mode):
    expected=generate(m,prompt,steps,mode);times=[]
    for _ in range(5):
        t=time.perf_counter();actual=generate(m,prompt,steps,mode);times.append(time.perf_counter()-t);assert actual==expected
    return {'tokens_per_second':steps/statistics.median(times),'seconds':times,'tokens':expected}
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(300080);torch.set_num_threads(2);torch.backends.quantized.engine='x86';tc.CONTEXT=96
    specs=[('wide',Wide,396640,'model','foundation34/wide-output'),('scale',scale.WideFF,258640,'wideff','foundation34/scale-output')]
    results={}
    for name,cls,step,stem,path in specs:
        d=root/path
        for l in (d/'SHA256SUMS').read_text().splitlines():
            h,n=l.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(d/n)==h
        tc.Model=cls;m,o,r,s=tc.load_checkpoint(d/f'{stem}-step{step}.pt');assert s==step
        assert tc.state_equal(m.state_dict(),load_file(str(d/f'{stem}-fp32.safetensors')));m.eval()
        q,layers=quant(m,'ff');q.eval()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            generate(q,torch.randint(0,200,(1,32)),4,'cache')
        ops=[e.key for e in prof.key_averages() if 'quantized::linear_dynamic' in e.key];assert ops
        results[name]={'step':step,'native_ops':ops,'cases':[]}
        for threads in (1,2,4):
            torch.set_num_threads(threads)
            for n in (16,64,90):
                prompt=torch.randint(0,200,(1,n));p=parity(m,prompt,24);qp=parity(q,prompt,24)
                assert p['max_logit_delta']<2e-4,p
                modes={k:bench(m,prompt,24,k) for k in ('original','last','cache')}
                qmodes={k:bench(q,prompt,24,k) for k in ('original','last','cache')}
                results[name]['cases'].append({'threads':threads,'prompt_tokens':n,'decode_tokens':24,'rollover_rebuilds':max(0,n+23-96),'fp32_parity':p,'int8_parity':qp,'fp32':modes,'int8':qmodes,'fp32_cache_speedup':modes['cache']['tokens_per_second']/modes['original']['tokens_per_second'],'int8_cache_speedup':qmodes['cache']['tokens_per_second']/qmodes['original']['tokens_per_second'],'int8_cache_vs_fp32_original':qmodes['cache']['tokens_per_second']/modes['original']['tokens_per_second']})
        file=out/(name+'-native-int8.pt');torch.save(q.state_dict(),file)
        restored,_=quant(cls(1028).eval(),'ff');restored.load_state_dict(torch.load(file,map_location='cpu',weights_only=True));restored.eval()
        test=torch.randint(0,200,(1,32));assert torch.equal(q(test),restored(test))
        print('F39_CACHE_RESULT',name,json.dumps(results[name]),flush=True)
    report={'results':results,'engine':torch.backends.quantized.engine,'scope':'native mixed precision x86; dynamic activation quantization can change cached logits; absolute-position overflow rebuilds','promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(f)}  {f.name}\n' for f in sorted(out.iterdir())))
if __name__=='__main__':main()
