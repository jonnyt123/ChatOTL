"""Stage-level AdamW portability probe. All outputs are detached candidates only."""
import hashlib
import importlib
import inspect
import json
import math
import pathlib
import resource
import sys
import numpy as np
import torch
from model import require,equal
from numerical76 import digest
import numerical79 as n

MODES=('expression_fp32','expression_fp64','native_primitives')
STAGES=('first_moment','second_moment','sqrt','denominator','decayed_weight','quotient','scaled_delta','candidate','stored_first','stored_second','stored_weight')

@torch.no_grad()
def transition(w,g,m,v,step,mode,*,fingerprints=True):
    require(mode in MODES and type(step) is int and step>0,'transition mode or step')
    require(all(t.dtype==torch.float32 and t.shape==w.shape and torch.isfinite(t).all() for t in (w,g,m,v)),'transition inputs')
    require(bool((v>=0).all()),'negative second moment')
    beta1,beta2=.9,.999
    lr,decay,eps=.00085,.01,1e-8
    bc1=1-beta1**step
    bc2=math.sqrt(1-beta2**step)
    if mode=='native_primitives':
        # Mirror the single-tensor AdamW primitive sequence on detached clones.
        # No call to optimizer.step; no live state changes.
        mm=m.lerp(g,1-beta1)
        vv=v.mul(beta2).addcmul(g,g,value=1-beta2)
    else:
        if mode=='expression_fp64':
            w,g,m,v=(t.double() for t in (w,g,m,v))
        mm=m*beta1+g*(1-beta1)
        vv=v*beta2+g.square()*(1-beta2)
    # F79 49761588552: torch CPU sqrt differed before rounding to storage.
    # Use the NumPy binary64 ufunc on contiguous CPU memory. Keep both
    # FP32 controls and the original candidate parity oracle unchanged.
    root=(torch.from_numpy(np.sqrt(vv.contiguous().numpy()))
          if mode=='expression_fp64' else vv.sqrt())
    denom=root/bc2+eps
    dw=w*(1-lr*decay)
    quotient=mm/denom
    delta=(lr/bc1)*quotient
    candidate=dw.addcdiv(mm,denom,value=-lr/bc1) if mode=='native_primitives' else dw-delta
    stored=tuple(t.float() for t in (mm,vv,candidate))
    if not fingerprints:
        return stored,None
    values=(mm,vv,root,denom,dw,quotient,delta,candidate,*stored)
    return stored,{k:n.fp(t) for k,t in zip(STAGES,values,strict=True)}

def state_digest(raw):
    if raw is None:return None
    return digest([*raw['model'].items(),('rng',raw['rng']),*((str(i)+'/'+k,t) for i,st in raw['optimizer']['state'].items() for k,t in st.items())])

def case(rows,seed,raw):
    original=state_digest(raw)
    torch.manual_seed(seed)
    model=n.prior.BindingNet()
    if raw is not None:
        model.load_state_dict(raw['model'])
        torch.set_rng_state(raw['rng'])
    initial=digest(model.state_dict().items())
    before=n.fp(torch.get_rng_state())
    x,t=n.parent.batch(rows,True,True)
    model.train()
    loss=n.prior.objective(model,rows,x,t)
    loss.backward()
    named=list(model.named_parameters())
    grads=[w.grad.detach().clone() for _,w in named]
    require(len(named)==13 and all(torch.isfinite(g).all() for g in grads),'gradients')
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    clipped=[w.grad.detach().clone() for _,w in named]
    ref_norm,ref_clipped=n.reference_clip(grads)
    stages={mode:{} for mode in MODES}
    candidates={mode:{} for mode in MODES}
    for i,(name,w) in enumerate(named):
        st=raw['optimizer']['state'][i] if raw is not None else dict(exp_avg=torch.zeros_like(w),exp_avg_sq=torch.zeros_like(w),step=torch.tensor(0.))
        step=int(st['step'].item())+1
        for mode in MODES:
            g=ref_clipped[i] if mode=='expression_fp64' else clipped[i]
            args=(w.detach(),g,st['exp_avg'],st['exp_avg_sq'],step)
            output,trace=transition(*args,mode)
            if mode!='native_primitives':
                require(equal(output,n.adam_candidate(*args,mode=='expression_fp64')),'F79 candidate parity')
            stages[mode][name]=trace
            candidates[mode][name]=[n.fp(z) for z in output]
    require(initial==digest(model.state_dict().items()) and original==state_digest(raw),'read-only mutation')
    return dict(inputs=digest([(str(i),z) for i,z in enumerate((*x,t))]),initial=initial,rng_before=before,
                rng_after=n.fp(torch.get_rng_state()),loss=n.fp(loss),gradients={k:n.fp(g) for (k,_),g in zip(named,grads,strict=True)},
                clip_norm=n.fp(norm),reference_norm=ref_norm,stages=stages,candidates=candidates,
                optimizer_updates=0,weights_unchanged=True)

def main(*args):
    *source,pin,old,profile,reference,out=args
    resource.setrlimit(resource.RLIMIT_CPU,(1200,1200))
    n.setup(profile)
    _,_,schedules,scope=n.l.inputs(source,pin)
    schedule=schedules['bind']
    reference=json.loads(pathlib.Path(reference).read_bytes())
    require(reference['profile']==profile and reference['trace']==scope['traces']['bind'],'reference scope')
    indices=sorted(set(reference['indices'])|{1,4096})
    require(indices==[0,1,2,2990,4096,5979],'indices')
    cases={}
    reference_matches={}
    for seed,suffix in ((73031,'a'),(73067,'b')):
        folder=pathlib.Path(old)/('context_control_'+suffix)
        states={'initial':None,'resume':torch.load(folder/'resume.pt',map_location='cpu',weights_only=True),
                'frozen':torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)}
        require(states['resume']['step']==5960 and states['frozen']['step']==5980,'snapshot steps')
        for i in indices:
            for label,raw in states.items():
                key=f'{seed}/{i}/{label}'
                cases[key]=case(schedule[i],seed,raw)
                if key in reference['cases']:
                    z=reference['cases'][key]
                    mode='expression_fp64' if profile=='portable' else 'expression_fp32'
                    reference_matches[key]=all(cases[key][f]==z[f] for f in ('inputs','initial','rng_before','rng_after','loss','gradients')) and cases[key]['candidates'][mode]==z['hypothetical_adamw']
    implementations={}
    for module in ('torch.optim.adam','torch.optim.adamw'):
        obj=importlib.import_module(module)
        for name in ('_single_tensor_adam','_single_tensor_adamw'):
            fn=getattr(obj,name,None)
            if fn is not None:
                implementations[module+'.'+name]=hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
    require(bool(implementations),'native implementation provenance')
    pathlib.Path(out).write_text(json.dumps(dict(schema='F79-stage-isolation-v1',profile=profile,indices=indices,trace=scope['traces']['bind'],
        cases=cases,reference_matches=reference_matches,native_source_sha256=implementations,torch=torch.__version__,
        nnpack_enabled=getattr(torch._C,'_get_nnpack_enabled',lambda:None)(),optimizer_updates=0,training_admission=0,promotion=False),indent=2,allow_nan=False)+'\n')
    print('F79_STAGE_PASS',profile,len(cases),'reference matches',sum(reference_matches.values()),len(reference_matches),'zero updates',flush=True)
if __name__=='__main__':main(*sys.argv[1:])
