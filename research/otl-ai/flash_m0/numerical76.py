"""F76 numerical preflight. Synthetic inputs, no optimizer creation or updates."""
import hashlib
import json
import os
import platform
import sys
import torch
from language71 import BindingNet,batch
from model import require

def digest(named):
    h=hashlib.sha256()
    for k,t in named:
        t=t.detach().cpu().contiguous()
        h.update(k.encode()+b'\0'+str(t.dtype).encode()+b'\0'+str(tuple(t.shape)).encode()+b'\0')
        h.update(t.numpy().tobytes())
    return h.hexdigest()

def fingerprint(controlled):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if controlled:
        require(os.environ.get('ATEN_CPU_CAPABILITY')=='default' and os.environ.get('MKL_CBWR')=='COMPATIBLE','controlled environment')
        torch.backends.mkldnn.enabled=False
    rows=[dict(a='a driver thanked a nurse',b='a nurse thanked a driver'),
          dict(a='a dog runs outside',b='a puppy runs outdoors'),
          dict(a='the child is not reading',b='the child reads'),
          dict(a='a red kite flies',b='a red kite flies')]
    x,_=batch(rows,True)
    results={}
    for seed in (73031,73067):
        torch.manual_seed(seed)
        m=BindingNet()
        before=digest(m.state_dict().items())
        rng_before=digest([('rng',torch.get_rng_state())])
        m.eval()
        with torch.no_grad():
            y=m(*x)
        inference=digest([(str(i),t) for i,t in enumerate(y)])
        m.train()
        n,s,t=m(*x)
        loss=n.square().mean()+s.square().mean()+t.square().mean()
        loss.backward()
        require(all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.parameters()),'finite gradients')
        require(before==digest(m.state_dict().items()),'no mutation')
        results[str(seed)]=dict(initial=before,rng_before=rng_before,inference=inference,
             training_forward=digest([('n',n),('s',s),('t',t),('loss',loss)]),
             gradients=digest([(k,w.grad) for k,w in m.named_parameters()]),
             rng_after=digest([('rng',torch.get_rng_state())]))
    return dict(controlled=controlled,results=results,optimizer_updates=0,training_admission=0,promotion=False,
                environment=dict(torch=torch.__version__,python=sys.version,platform=platform.platform(),
                    cpu=torch.backends.cpu.get_cpu_capability(),mkldnn=torch.backends.mkldnn.enabled,
                    threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
                    hash_seed=os.environ.get('PYTHONHASHSEED'),aten=os.environ.get('ATEN_CPU_CAPABILITY'),
                    mkl=os.environ.get('MKL_CBWR')))

if __name__=='__main__':
    print(json.dumps(fingerprint(sys.argv[1]=='controlled'),sort_keys=True,allow_nan=False))
