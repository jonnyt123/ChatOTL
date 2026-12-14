"""Isolated context capacity probe, no optimizer updates, no corpus imports."""
import argparse, json, pathlib, resource, statistics, subprocess, sys, time, platform
from dataclasses import dataclass,asdict
import torch
from model import Flash,encode_example,objective,EOS,BOS,USER,ASSISTANT,require
from hier54 import Hierarchical,fixture54
@dataclass(frozen=True)
class LongConfig:
    vocab:int=261
    width:int=128
    layers:int=4
    heads:int=4
    ff:int=384
    context:int=256
    def __post_init__(self):
        require(self.context in (256,512,1024) and 261<=self.vocab<=1024,'invalid context or vocab')
        require((self.width,self.layers,self.heads,self.ff)==(128,4,4,384),'fixed probe architecture')
def probe(n,out):
    torch.set_num_threads(4);torch.manual_seed(54001);torch.use_deterministic_algorithms(True)
    # Same non-position weights and identical positional prefix across arms.
    full=Flash(LongConfig(context=1024));m=Flash(LongConfig(context=n))
    sd=full.state_dict();sd['pos.weight']=sd['pos.weight'][:n].clone();m.load_state_dict(sd);del full,sd
    g=torch.Generator().manual_seed(54002)
    x=torch.randint(5,261,(1,1024),generator=g)[:,:n].contiguous();x[0,:2]=torch.tensor([BOS,USER]);x[0,n//2]=ASSISTANT
    y=torch.full_like(x,-100);y[:,n//2:-1]=x[:,n//2+1:];y[:,-1]=EOS
    m.eval()
    with torch.inference_mode():
        z=m(x);assert z.shape==(1,n,261) and torch.isfinite(z).all()
        modified=x.clone();modified[:,n//2+1:]=torch.randint(5,261,(1,n-n//2-1),generator=g)
        delta=float((z[:,:n//2+1]-m(modified)[:,:n//2+1]).abs().max());assert delta<=1e-5
        prefix=z[:,:64].clone()
        times=[]
        for _ in range(5):
            t=time.perf_counter();m(x);times.append(time.perf_counter()-t)
    del z
    m.train();t=time.perf_counter();loss=objective(m(x),y);loss.backward();backward=time.perf_counter()-t
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    try:m(torch.ones(1,n+1,dtype=torch.long))
    except ValueError:pass
    else:raise AssertionError('overflow accepted')
    result={'context':n,'parameters':sum(p.numel() for p in m.parameters()),'batch':1,'supervised_targets':int(y.ne(-100).sum()),
            'forward_median_ms':statistics.median(times)*1000,'forward_backward_ms':backward*1000,
            'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'future_invariance_max_delta':delta,
            'loss':float(loss.detach()),'prefix_logits':prefix.tolist(),'optimizer_updates':0}
    out.write_text(json.dumps(result))
def main(out):
    out.mkdir(parents=True,exist_ok=False)
    rows=fixture54();train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']!='train']
    t=Hierarchical.fit(train)
    assert any(max(p)>=261 for p in t.merges)
    for r in rows:
        for k in ('prompt','answer'):assert t.decode(t.encode(r[k]))==r[k]
    from model import Tokenizer
    for n in (256,512,1024):
        x,y=encode_example({'prompt':'a'*(n-4),'answer':'b'},Tokenizer(),n)
        assert len(x)==n and y[-1]==EOS and y.count(EOS)==1
        try:encode_example({'prompt':'a'*(n-3),'answer':'b'},Tokenizer(),n)
        except ValueError:pass
        else:raise AssertionError('truncated example accepted')
    torch.set_num_threads(4);torch.manual_seed(54003)
    hmodel=Flash(LongConfig(vocab=t.vocab,context=256))
    x,y=encode_example(val[0],t,256)
    with torch.inference_mode():assert hmodel(torch.tensor([x])).shape==(1,len(x),t.vocab)
    del hmodel
    arms=[]
    for n in (256,512,1024):
        p=out/f'context-{n}.json'
        subprocess.run([sys.executable,__file__,'--probe',str(n),str(p)],check=True,timeout=120)
        arms.append(json.loads(p.read_text()))
    ref=torch.tensor(arms[0]['prefix_logits'])
    for a in arms:
        delta=float((ref-torch.tensor(a.pop('prefix_logits'))).abs().max());assert delta<=1e-5
        a['cross_context_prefix_max_delta']=delta
        (out/f"context-{a['context']}.json").write_text(json.dumps(a,indent=2)+'\n')
    report={'scope':'synthetic integration only; no optimization, no long-context language qualification','torch':torch.__version__,'threads':4,'cpu':next((l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),'tokenizer':t.manifest(),'train_fixtures':len(train),'validation_fixtures':len(val),'validation_bytes':sum(len(r[k].encode()) for r in val for k in ('prompt','answer')),'validation_tokens':sum(len(t.encode(r[k])) for r in val for k in ('prompt','answer')),'contexts':arms,'hierarchical_model_forward_verified':True,'exact_eos_boundary_verified':True}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    print('FLASH54_CONTEXT',json.dumps({k:v for k,v in report.items() if k!='tokenizer'}),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--probe':probe(int(sys.argv[2]),pathlib.Path(sys.argv[3]))
    else:main(pathlib.Path(sys.argv[1]))
