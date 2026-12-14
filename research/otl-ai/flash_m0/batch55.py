"""Batch-eight synthetic-only context qualification; no real corpus imports.
Four primary and four replay updates per context, fixed separately from real pilot.
"""
import collections,hashlib,json,pathlib,random,resource,statistics,subprocess,sys,tempfile,time
import torch
from model import Flash,Tokenizer,collate,objective,equal,optimizer,encode_example,EOS,PAD
from context54 import LongConfig
from hier54 import canonical
def fixtures(n):
    if n not in (256,512,1024):raise ValueError('context')
    rng=random.Random(55001);rows=[]
    for i in range(32):
        length=n if i%8==0 else max(12,n*(1+i%7)//8)
        a=max(1,(length-3)//3);p=length-3-a
        rows.append(dict(id=f'F55-{n}-{i}',prompt=''.join(rng.choices('abcdefghijklmnop',k=p)),answer=''.join(rng.choices('qrstuvwxyz012345',k=a))))
    return rows
def batches(rows,n,bucket):
    if rows!=fixtures(n):raise ValueError('exact synthetic fixtures required')
    t=Tokenizer();order=list(range(len(rows)))
    if bucket:order.sort(key=lambda i:(len(encode_example(rows[i],t,n)[0]),i))
    return [[rows[i] for i in order[j:j+8]] for j in range(0,len(order),8)]
def batch_data(rows,n):
    x,y=collate(rows,Tokenizer(),n)
    assert x.shape[0]==8 and int(y.eq(EOS).sum())==8
    assert bool((y[x==PAD]==-100).all())
    return x,y
def accounting(x,y):
    return dict(padded_positions=x.numel(),nonpadding_positions=int(x.ne(PAD).sum()),response_targets=int(y.ne(-100).sum()),eos=int(y.eq(EOS).sum()))
def init(n):
    torch.manual_seed(55002);full=Flash(LongConfig(context=1024));m=Flash(LongConfig(context=n))
    sd=full.state_dict();sd['pos.weight']=sd['pos.weight'][:n].clone();m.load_state_dict(sd)
    return m
def step(m,o,x,y):
    o.zero_grad(set_to_none=True);loss=objective(m(x),y);assert torch.isfinite(loss)
    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step()
    return float(loss.detach())
def sum_counts(seq):
    c=collections.Counter()
    for x,y in seq:c.update(accounting(x,y))
    return dict(c)
def probe(n,out):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    rows=fixtures(n);m=init(n);m.eval()
    seq={k:[batch_data(r,n) for r in batches(rows,n,k=='bucket')] for k in ('original','bucket')}
    assert sorted(r['id'] for b in batches(rows,n,True) for r in b)==sorted(r['id'] for r in rows)
    # Full batch-eight dense shape, distinct fixed inputs.
    rng=torch.Generator().manual_seed(55003)
    x=torch.randint(5,261,(8,n),generator=rng);y=torch.full_like(x,-100);y[:,n//2:-1]=x[:,n//2+1:];y[:,-1]=EOS
    with torch.inference_mode():
        z=m(x);changed=x.clone();changed[:,n//2+1:]=torch.randint(5,261,(8,n-n//2-1),generator=rng)
        delta=float((z[:,:n//2+1]-m(changed)[:,:n//2+1]).abs().max());assert delta<=1e-5
        del z
        times=[]
        for _ in range(5):
            t=time.perf_counter();m(x);times.append(time.perf_counter()-t)
        # Padding cannot affect earlier valid positions under causal attention.
        px,py=seq['original'][0];base=m(px);modified=px.clone();modified[px==PAD]=7
        pad_delta=float((base[px!=PAD]-m(modified)[px!=PAD]).abs().max());assert pad_delta<=1e-5
        del base
    m.train();t=time.perf_counter();loss=objective(m(x),y);loss.backward();fb=time.perf_counter()-t
    m.zero_grad(set_to_none=True)
    timings={}
    # Same model/rows, different order only; no optimizer update during timing.
    for k,bs in seq.items():
        ts=[]
        for _ in range(3):
            t=time.perf_counter()
            for bx,by in bs:
                m.zero_grad(set_to_none=True);objective(m(bx),by).backward()
            ts.append(time.perf_counter()-t)
        timings[k]={**sum_counts(bs),'forward_backward_epoch_median_seconds':statistics.median(ts)}
    m.zero_grad(set_to_none=True)
    # Exact interrupted continuation on the bucket schedule.
    m=init(n);o=optimizer(m);losses=[step(m,o,bx,by) for bx,by in seq['bucket']]
    a=init(n);ao=optimizer(a);replay=[step(a,ao,*b) for b in seq['bucket'][:2]]
    scope=hashlib.sha256(canonical(rows)).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        p=pathlib.Path(td)/'state.pt'
        torch.save(dict(model=a.state_dict(),optimizer=ao.state_dict(),rng=torch.get_rng_state(),step=2,context=n,fixture_sha256=scope),p)
        d=torch.load(p,map_location='cpu',weights_only=True);assert d['step']==2 and d['context']==n and d['fixture_sha256']==scope
        a=init(n);a.load_state_dict(d['model']);ao=optimizer(a);ao.load_state_dict(d['optimizer']);torch.set_rng_state(d['rng'])
        replay.extend(step(a,ao,*b) for b in seq['bucket'][2:])
        assert losses==replay and equal(m.state_dict(),a.state_dict()) and equal(o.state_dict(),ao.state_dict())
        torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),step=4,context=n,fixture_sha256=scope),p)
        checkpoint_hash=hashlib.sha256(p.read_bytes()).hexdigest()
    try:encode_example({'prompt':'a'*(n-3),'answer':'b'},Tokenizer(),n)
    except ValueError:pass
    else:raise AssertionError('overflow accepted')
    r=dict(context=n,batch=8,parameters=sum(p.numel() for p in m.parameters()),dense_forward_ms=1000*statistics.median(times),dense_forward_backward_ms=1000*fb,
           dense_positions=x.numel(),dense_positions_per_second=x.numel()/fb,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           future_delta=delta,padding_delta=pad_delta,strategies=timings,primary_updates=4,replay_updates=4,
           primary_positions=timings['bucket']['padded_positions'],replay_positions=timings['bucket']['padded_positions'],
           primary_targets=timings['bucket']['response_targets'],recovery_bit_exact=True,checkpoint_sha256=checkpoint_hash,
           fixture_sha256=scope,losses=losses,scope='synthetic engineering only; temporary checkpoint discarded')
    out.write_text(json.dumps(r,indent=2)+'\n');print('FLASH55_BATCH',json.dumps(r),flush=True)
def main(out):
    out.mkdir(parents=True,exist_ok=False);results=[]
    for n in (256,512,1024):
        p=out/f'batch-{n}.json';subprocess.run([sys.executable,__file__,'--probe',str(n),str(p)],check=True,timeout=240)
        results.append(json.loads(p.read_text()))
    report=dict(scope='synthetic engineering only; no real training or quality qualification',torch=torch.__version__,threads=4,
                cpu=next((l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),contexts=results,
                primary_updates=sum(r['primary_updates'] for r in results),replay_updates=sum(r['replay_updates'] for r in results),
                primary_positions=sum(r['primary_positions'] for r in results),replay_positions=sum(r['replay_positions'] for r in results))
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='--probe':probe(int(sys.argv[2]),pathlib.Path(sys.argv[3]))
    else:main(pathlib.Path(sys.argv[1]))
