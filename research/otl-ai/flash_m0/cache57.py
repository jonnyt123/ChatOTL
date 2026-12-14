"""F57 bounded batch-one KV cache for existing Flash absolute positions.
No sliding-window approximation, no external weights, no training.
"""
import torch
from model import F,require,EOS,PAD,BOS,USER,ASSISTANT
class Cache:
    def __init__(self,model):
        require(not model.training,'evaluation mode required')
        self.m=model;self.n=0;c=model.config
        self.kv=[(torch.empty(1,c.heads,c.context,c.width//c.heads),torch.empty(1,c.heads,c.context,c.width//c.heads)) for _ in model.blocks]
    @property
    def bytes(self):return sum(t.numel()*t.element_size() for p in self.kv for t in p)
    @torch.inference_mode()
    def append(self,x):
        m=self.m;require(not m.training,'evaluation mode required')
        require(x.device.type=='cpu' and x.dtype==torch.long and x.ndim==2 and x.shape[0]==1 and x.shape[1]>0,'batch-one CPU integer IDs')
        t=x.shape[1];end=self.n+t
        require(end<=m.config.context,'context overflow')
        require(bool(((x>=0)&(x<m.config.vocab)&(x!=PAD)).all()),'invalid or padding ID')
        z=m.embed(x)+m.pos(torch.arange(self.n,end))
        # Offset-aware mask for chunked prefill; single token attends to all cached keys.
        mask=None if t==1 or self.n==0 else torch.arange(end)[None,:]<=torch.arange(self.n,end)[:,None]
        for b,(keys,values) in zip(m.blocks,self.kv):
            q,k,v=b.qkv(b.n1(z)).view(1,t,3,b.h,b.d).permute(2,0,3,1,4).unbind(0)
            keys[:,:,self.n:end].copy_(k);values[:,:,self.n:end].copy_(v)
            a=F.scaled_dot_product_attention(q,keys[:,:,:end],values[:,:,:end],attn_mask=mask,is_causal=self.n==0 and t>1,dropout_p=0.)
            z=z+b.proj(a.transpose(1,2).contiguous().view(1,t,-1))
            z=z+b.ff(b.n2(z))
        logits=F.linear(m.norm(z),m.embed.weight)
        require(bool(torch.isfinite(logits).all()),'nonfinite logits')
        self.n=end
        return logits
@torch.inference_mode()
def decode(m,ids,limit,cached):
    require(type(limit)==int and 0<limit<=256,'generation budget')
    require(isinstance(ids,list) and len(ids)>0 and len(ids)<=m.config.context,'prompt length')
    require(all(type(i)==int and 0<=i<m.config.vocab and i!=PAD for i in ids),'invalid ID')
    m.eval();seq=list(ids);out=[];reason='budget'
    c=Cache(m) if cached else None
    import time
    start=time.perf_counter();first=None;last=None
    for j in range(limit):
        if len(seq)>m.config.context:reason='context';break
        x=torch.tensor([seq if not cached or j==0 else seq[-1:]])
        z=(c.append(x) if cached else m(x))[0,-1].clone()
        require(bool(torch.isfinite(z).all()),'nonfinite logits')
        z[[PAD,BOS,USER,ASSISTANT]]=-torch.inf
        i=int(z.argmax())
        if first is None:first=time.perf_counter()-start
        if i==EOS:reason='eos';break
        seq.append(i);out.append(i);last=time.perf_counter()-start
    elapsed=time.perf_counter()-start
    return dict(ids=out,stop_reason=reason,first_seconds=first,total_seconds=elapsed,last_token_seconds=last,cache_bytes=c.bytes if c else 0)
