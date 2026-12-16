"""F79 operator-level portability diagnostics: no parameter updates or optimizer steps."""
import hashlib
import json
import math
import os
import pathlib
import platform
import sys
import torch
from torch.nn import functional as F
from model import require,equal
from numerical76 import digest
import language76 as l
import language71 as prior
import language75 as parent
import pairs69 as p

PROFILES=('controlled','portable')
def setup(profile):
    require(profile in PROFILES,'profile')
    l.controlled()
    if profile=='portable':
        torch.backends.nnpack.set_flags(False)
        torch.set_flush_denormal(False)
    require(not torch.backends.mkldnn.enabled,'mkldnn')

def fp(t):
    require(bool(torch.isfinite(t).all()),'nonfinite diagnostic')
    return digest([('value',t)])

def reference_clip(grads):
    # Fixed order reduction in binary64, no mutation.
    norm=math.sqrt(math.fsum(float(x)*float(x) for g in grads for x in g.detach().reshape(-1).tolist()))
    factor=min(1.,1./(norm+1e-6))
    return norm,[g*factor for g in grads]

def adam_candidate(w,g,m,v,step,portable):
    # Out-of-place arithmetic only. Candidate values are never installed.
    beta1,beta2=.9,.999
    if portable:
        w,g,m,v=(t.double() for t in (w,g,m,v))
    mm=m*beta1+g*(1-beta1)
    vv=v*beta2+g.square()*(1-beta2)
    denom=vv.sqrt()/math.sqrt(1-beta2**step)+1e-8
    candidate=w*(1-.00085*.01)-(.00085/(1-beta1**step))*(mm/denom)
    return tuple(t.float() for t in (mm,vv,candidate))

def trace_forward(m,x):
    # Fingerprint named intermediates in execution order; independent parity
    # with the authoritative forward is checked at every diagnostic case.
    ids,flags,align=x
    trace={}
    def take(k,t):
        trace[k]=fp(t)
        return t
    mask=ids.ne(0).unsqueeze(-1)
    embedded=take('embedding',m.word(ids))
    x=take('features',torch.cat((embedded,flags),-1))
    h=take('convolution',m.local(x.transpose(1,2)).transpose(1,2))
    h=take('local_gelu',F.gelu(h))
    tags=take('role_linear',m.tag(h))
    prob=take('role_softmax',tags.softmax(-1))
    other=(torch.arange(len(ids))^1)[:,None]
    j=align.clamp_min(0)
    valid=align.ge(0).unsqueeze(-1)
    partner=take('partner',h[other,j]*valid)
    aligned=take('aligned',prob[other,j]*valid)
    rel=take('relations',prior.relations(prob,align))
    v=take('compare_linear',m.compare(torch.cat((h,partner,(h-partner).abs(),prob,aligned,(prob-aligned).abs(),flags,rel),-1)))
    v=take('compare_gelu',F.gelu(v))
    mean=take('mean_pool',(v*mask).sum(1)/mask.sum(1))
    maximum=take('max_pool',v.masked_fill(~mask,-1e4).amax(1))
    pooled=torch.cat((mean,maximum),1)
    a,b=pooled[::2],pooled[1::2]
    r=rel.amax(1)
    z=take('shared_linear',m.shared[0](torch.cat((a,b,(a-b).abs(),a*b,r[::2],r[1::2]),1)))
    z=take('shared_gelu',m.shared[1](z))
    z=take('dropout',m.shared[2](z))
    n=take('nli_linear',m.nli(z))
    logp=take('nli_logp',torch.cat((F.logsigmoid(n[:,:1]),F.logsigmoid(-n[:,:1])+n[:,1:].log_softmax(1)),1))
    s=take('paraphrase',m.paraphrase(z))
    return (logp,s,tags),trace

def diagnose(rows,seed,raw,profile):
    torch.manual_seed(seed)
    m=prior.BindingNet()
    if raw is not None:
        m.load_state_dict(raw['model'])
        torch.set_rng_state(raw['rng'])
    before=digest(m.state_dict().items())
    rng=torch.get_rng_state().clone()
    x,targets=parent.batch(rows,True,True)
    inputs=digest([(str(i),t) for i,t in enumerate((*x,targets))])
    m.train()
    y,trace=trace_forward(m,x)
    traced_rng=torch.get_rng_state().clone()
    torch.set_rng_state(rng)
    actual=m(*x)
    require(equal(y,actual) and torch.equal(traced_rng,torch.get_rng_state()),'authoritative forward parity')
    torch.set_rng_state(rng)
    loss=prior.objective(m,rows,x,targets)
    loss.backward()
    named=list(m.named_parameters())
    grads=[w.grad.detach().clone() for _,w in named]
    require(all(torch.isfinite(g).all() for g in grads),'gradients')
    gradient_hashes={k:fp(g) for (k,_),g in zip(named,grads,strict=True)}
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    clipped=[w.grad.detach().clone() for _,w in named]
    ref_norm,ref_clipped=reference_clip(grads)
    candidate={}
    for i,((k,w),g) in enumerate(zip(named,ref_clipped if profile=='portable' else clipped,strict=True)):
        st=raw['optimizer']['state'][i] if raw is not None else dict(exp_avg=torch.zeros_like(w),exp_avg_sq=torch.zeros_like(w),step=torch.tensor(0.))
        candidate[k]=[fp(t) for t in adam_candidate(w.detach(),g,st['exp_avg'],st['exp_avg_sq'],int(st['step'].item())+1,profile=='portable')]
    require(before==digest(m.state_dict().items()),'parameter mutation')
    return dict(inputs=inputs,initial=before,rng_before=fp(rng),rng_after=fp(torch.get_rng_state()),
                operators=trace,loss=fp(loss),gradients=gradient_hashes,clip_norm=fp(norm),
                clipped={k:fp(g) for (k,_),g in zip(named,clipped,strict=True)},
                reference_norm=ref_norm,reference_clipped={k:fp(g) for (k,_),g in zip(named,ref_clipped,strict=True)},
                hypothetical_adamw=candidate,optimizer_updates=0,weights_unchanged=True)

def main(*args):
    *source,pin,old,profile,out=args
    setup(profile)
    held,probe,schedules,scope=l.inputs(source,pin)
    schedule=schedules['bind']
    bind=next(i for i,rows in enumerate(schedule) if rows[6]['source']=='binding')
    indices=sorted({0,bind,2990,5979})
    cases={}
    for seed,suffix in ((73031,'a'),(73067,'b')):
        raw=torch.load(pathlib.Path(old)/('context_control_'+suffix)/'checkpoint.pt',map_location='cpu',weights_only=True)
        require(raw['step']==5980 and raw['arm']=='context_control_'+suffix,'frozen checkpoint')
        before=digest(raw['model'].items())
        for i in indices:
            for stage,checkpoint in (('initial',None),('frozen',raw)):
                cases[f'{seed}/{i}/{stage}']=diagnose(schedule[i],seed,checkpoint,profile)
        require(before==digest(raw['model'].items()),'frozen weights changed')
    result=dict(schema='F79-operator-diagnostic-v1',profile=profile,indices=indices,trace=scope['traces']['bind'],
                cases=cases,environment=dict(cpu=platform.processor(),torch=torch.__version__,python=sys.version,
                dispatch=torch.backends.cpu.get_cpu_capability(),nnpack=torch.backends.nnpack.flags is not None,
                nnpack_enabled=profile!='portable',mkldnn=torch.backends.mkldnn.enabled,
                aten=os.environ.get('ATEN_CPU_CAPABILITY'),mkl=os.environ.get('MKL_CBWR')),
                optimizer_updates=0,training_admission=0,final_evaluation_admission=0,promotion=False)
    pathlib.Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('F79_DIAGNOSTIC_PASS',profile,len(cases),'zero optimizer updates',flush=True)
if __name__=='__main__':main(*sys.argv[1:])
