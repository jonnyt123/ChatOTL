"""F56 matched synthetic context1024 memory experiment.
Exactly four logical updates per arm and four replay updates; no corpus imports.
"""
import collections,hashlib,json,math,os,pathlib,random,resource,signal,statistics,subprocess,sys,tempfile,time
import torch
from torch.utils.checkpoint import checkpoint
from torch.nn.attention import sdpa_kernel,SDPBackend
from model import F,EOS,PAD,Tokenizer,encode_example,optimizer,equal,require
from batch55 import fixtures,batch_data,init,accounting
from hier54 import canonical
MODES={'full':(8,False),'micro2':(2,False),'checkpoint':(8,True),'micro2-checkpoint':(2,True)}
N=1024
def schedule(rows,seed=56001):
    require(rows==fixtures(N),'exact synthetic fixture scope')
    require(type(seed)==int,'seed')
    rng=random.Random(seed);order=list(range(len(rows)));rng.shuffle(order)
    groups=[]
    for start in range(0,len(order),16):
        block=order[start:start+16]
        block.sort(key=lambda i:len(encode_example(rows[i],Tokenizer(),N)[0]))
        groups.extend(block[i:i+8] for i in range(0,len(block),8))
    rng.shuffle(groups)
    for g in groups:rng.shuffle(g)
    assert sorted(i for g in groups for i in g)==list(range(32))
    return groups
def forward(m,x,ck):
    require(x.ndim==2 and 0<x.shape[1]<=m.config.context,'context')
    z=m.embed(x)+m.pos(torch.arange(x.shape[1],device=x.device))
    for b in m.blocks:z=checkpoint(b,z,use_reentrant=False) if ck else b(z)
    return F.linear(m.norm(z),m.embed.weight)
def gradient(m,x,y,micro,ck,math_attention=False):
    """Normalize across ALL supervised targets, including weighted EOS.
    Microbatches trim right padding only; one clipping/optimizer step per logical batch.
    """
    require(micro in (2,8) and len(x)==len(y)==8,'logical batch')
    require(x.shape==y.shape and bool((y[x==PAD]==-100).all()),'padding')
    denom=int(y.ne(-100).sum())+3*int(y.eq(EOS).sum())
    require(denom>0 and int(y.eq(EOS).sum())==8,'EOS/target count')
    m.zero_grad(set_to_none=True);loss=0.;positions=0
    for i in range(0,8,micro):
        bx,by=x[i:i+micro],y[i:i+micro]
        width=int(bx.ne(PAD).sum(1).max())
        bx,by=bx[:,:width],by[:,:width]
        require(bool((by.eq(EOS).sum(1)==1).all()),'EOS lost')
        positions+=bx.numel()
        def calculate():
            logits=forward(m,bx,ck)
            per=F.cross_entropy(logits.transpose(1,2),by,ignore_index=-100,reduction='none')
            return (per*(1+3*by.eq(EOS).to(per.dtype))).sum()/denom
        if math_attention:
            with sdpa_kernel(SDPBackend.MATH):
                v=calculate();v.backward()
        else:
            v=calculate();v.backward()
        require(bool(torch.isfinite(v)),'nonfinite loss');loss+=float(v.detach())
    require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()),'bad gradient')
    return loss,positions
def run(mode,replay,out):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    micro,ck=MODES[mode];rows=fixtures(N);order=schedule(rows)
    scope=hashlib.sha256(canonical({'rows':rows,'order':order,'mode':mode})).hexdigest()
    bs=[batch_data([rows[i] for i in g],N) for g in order]
    m=init(N);o=optimizer(m);losses=[];positions=0;times=[];cpu0=time.process_time()
    for i,(x,y) in enumerate(bs):
        t=time.perf_counter();loss,p=gradient(m,x,y,micro,ck)
        if i==0:torch.save({k:v.grad.detach().clone() for k,v in m.named_parameters()},out/'grad.pt')
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step()
        losses.append(loss);positions+=p;times.append(time.perf_counter()-t)
        if replay and i==1:
            path=out/'half.pt'
            torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state(),step=2,scope=scope),path)
            d=torch.load(path,map_location='cpu',weights_only=True)
            require(d['scope']==scope and d['step']==2,'checkpoint scope')
            del m,o
            m=init(N);m.load_state_dict(d['model']);o=optimizer(m);o.load_state_dict(d['optimizer']);torch.set_rng_state(d['rng']);del d;path.unlink()
    counts=collections.Counter()
    for x,y in bs:counts.update(accounting(x,y))
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state(),step=4,scope=scope),out/'final.pt')
    report=dict(mode=mode,replay=replay,logical_updates=4,logical_batch=8,microbatch=micro,checkpointing=ck,
        logical_padded_positions=counts['padded_positions'],executed_padded_positions=positions,
        nonpadding_positions=counts['nonpadding_positions'],targets=counts['response_targets'],eos=counts['eos'],
        step_seconds=times,wall_step_seconds=sum(times),positions_per_second=positions/sum(times),
        useful_positions_per_second=counts['nonpadding_positions']/sum(times),process_cpu_seconds=time.process_time()-cpu0,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,losses=losses,
        schedule_sha256=hashlib.sha256(canonical(order)).hexdigest(),fixture_sha256=hashlib.sha256(canonical(rows)).hexdigest())
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
def attention(out):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    rows=fixtures(N);x,y=batch_data([rows[i] for i in schedule(rows)[-1]],N)
    m=init(N);t=time.perf_counter();a,p=gradient(m,x,y,2,False);default_time=time.perf_counter()-t
    g={k:v.grad.detach().clone() for k,v in m.named_parameters()}
    t=time.perf_counter();b,q=gradient(m,x,y,2,False,True);math_time=time.perf_counter()-t
    delta=max(float((g[k]-v.grad).abs().max()) for k,v in m.named_parameters())
    report=dict(scope='matched micro2 attention diagnostic, zero optimizer updates',default_loss=a,math_loss=b,gradient_max_abs_delta=delta,
        default_seconds=default_time,math_seconds=math_time,positions_each=p,parity=abs(a-b)<=1e-5 and delta<=1e-5)
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
def compare(a,b):
    """Numerical cross-mode comparison, never claim bit-exact across reduction orders."""
    ga=torch.load(a/'grad.pt',weights_only=True);gb=torch.load(b/'grad.pt',weights_only=True)
    grad=max(float((ga[k]-gb[k]).abs().max()) for k in ga)
    aa=torch.load(a/'final.pt',weights_only=True);bb=torch.load(b/'final.pt',weights_only=True)
    param=max(float((aa['model'][k]-bb['model'][k]).abs().max()) for k in aa['model'])
    opt=max(float((aa['optimizer']['state'][k][j]-bb['optimizer']['state'][k][j]).abs().max())
            for k in aa['optimizer']['state'] for j in aa['optimizer']['state'][k])
    return dict(gradient_max_abs_delta=grad,parameter_max_abs_delta=param,optimizer_max_abs_delta=opt,
        within_tolerance=grad<=1e-5 and param<=5e-5 and opt<=1e-5)
def launch(args,d):
    """Fixed child workload; one process with threaded CPU, no descendant spawning.
    Hard per-child 120 CPU seconds, wall timeout, wait4 aggregate thread CPU.
    """
    d.mkdir()
    def setup():resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    proc=subprocess.Popen([sys.executable,__file__,*args,str(d)],start_new_session=True,preexec_fn=setup)
    deadline=time.monotonic()+180;timeout=False
    try:
        while True:
            pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
            if pid:break
            if time.monotonic()>=deadline:
                timeout=True;os.killpg(proc.pid,signal.SIGKILL);pid,status,usage=os.wait4(proc.pid,0);break
            time.sleep(.02)
        proc.returncode=os.waitstatus_to_exitcode(status)
    except BaseException:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        try:os.waitpid(proc.pid,0)
        except ChildProcessError:pass
        raise
    require(proc.returncode==0 and not timeout,'bounded neural child failed')
    return usage.ru_utime+usage.ru_stime
def main(out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    cpu0=time.process_time();total=0.;reports={}
    with tempfile.TemporaryDirectory() as td:
        root=pathlib.Path(td)
        for mode in MODES:
            a=root/(mode+'-primary');b=root/(mode+'-replay')
            ca=launch(['--run',mode,'0'],a);cb=launch(['--run',mode,'1'],b);total+=ca+cb
            r=json.loads((a/'metrics.json').read_text());s=json.loads((b/'metrics.json').read_text())
            exact=equal(torch.load(a/'final.pt',weights_only=True),torch.load(b/'final.pt',weights_only=True)) and r['losses']==s['losses']
            require(exact,'recovery regression')
            loss_delta=max(abs(x-y) for x,y in zip(r['losses'],json.loads((root/'full-primary'/'metrics.json').read_text())['losses']))
            parity=compare(root/'full-primary',a);parity['loss_max_abs_delta']=loss_delta;parity['within_tolerance'] &= loss_delta<=1e-5
            r.update(recovery_bit_exact=exact,replay_metrics=s,primary_child_cpu_seconds=ca,replay_child_cpu_seconds=cb,comparison_to_full=parity)
            reports[mode]=r
            print('FLASH56_ARM',json.dumps(r),flush=True)
        d=root/'attention';ac=launch(['--attention'],d);total+=ac
        ar=json.loads((d/'metrics.json').read_text());ar['child_cpu_seconds']=ac
    report=dict(scope='synthetic-only engineering, no real pilot or model qualification',arms=reports,attention=ar,
        child_cpu_seconds=total,parent_cpu_seconds=time.process_time()-cpu0,hard_child_cpu_reservation_seconds=1080,
        primary_updates=16,replay_updates=16,primary_positions=sum(r['executed_padded_positions'] for r in reports.values()),
        replay_positions=sum(r['replay_metrics']['executed_padded_positions'] for r in reports.values()),
        primary_targets=sum(r['targets'] for r in reports.values()),primary_eos=sum(r['eos'] for r in reports.values()),
        training_admission=0,final_evaluation_admission=0,torch=torch.__version__,cpu=next((l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'))
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='--run':run(sys.argv[2],sys.argv[3]=='1',pathlib.Path(sys.argv[4]))
    elif sys.argv[1]=='--attention':attention(pathlib.Path(sys.argv[2]))
    else:main(pathlib.Path(sys.argv[1]))
