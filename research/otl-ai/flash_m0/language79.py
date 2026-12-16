"""F79 reserved portable replication. AdamW is used only as a state container."""
import json
import os
import pathlib
import resource
import sys
import time

import torch
from safetensors.torch import save_file, load_file

import language75 as l
import language76 as base
import numerical79 as n
import pairs69 as p
from model import equal, require
from numerical79_stages import transition

ARMS = base.ARMS
WORK = base.WORK
SOURCE = 'c18a691a686e21b928c0fe07aaf9a1dab762162a'


@torch.no_grad()
def install(model, opt, step):
    params = list(model.parameters())
    require(len(params) == 13 and 1 <= step <= 5980, 'step scope')
    norm, grads = n.reference_clip([w.grad for w in params])
    pending = []
    for w, g in zip(params, grads, strict=True):
        state = opt.state[w]
        if not state:
            require(step == 1, 'missing state')
            state.update(step=torch.tensor(0.), exp_avg=torch.zeros_like(w),
                         exp_avg_sq=torch.zeros_like(w))
        require(state['step'].item() == step - 1, 'optimizer step')
        values, _ = transition(w, g, state['exp_avg'], state['exp_avg_sq'],
                               step, 'expression_fp64', fingerprints=False)
        require(all(torch.isfinite(t).all() for t in values), 'nonfinite update')
        pending.append((w, state, values))
    for w, state, (m, v, candidate) in pending:
        state['exp_avg'], state['exp_avg_sq'] = m, v
        state['step'].fill_(step)
        w.copy_(candidate)


def advance(m, o, arm, batches, start, end, trace):
    m.train()
    losses = []
    for i in range(start, end):
        rows = batches[i]
        x, t = l.batch(rows, True, True)
        require(len(rows) == 8 and 2*x[0].numel() <= 2048 and len(trace) < 6000, 'budget')
        trace.append(p.trace(rows))
        o.zero_grad(set_to_none=True)
        loss = l.objective(m, rows, x, t, arm)
        require(bool(torch.isfinite(loss)), 'loss')
        loss.backward()
        install(m, o, i+1)
        losses.append(float(loss.detach()))
        if len(trace) % 500 == 0:
            print('F79_PROGRESS', arm, len(trace), time.process_time(), flush=True)
    return losses

def main(*args):
    *source,pin,replica,out=args
    require(replica in WORK['replicas'],'replica')
    require(os.environ.get('F79_CLAIM') and os.environ.get('F79_RESERVATION'), 'reservation')
    require((l.d.STEPS,l.d.REPLAY,l.d.POSITIONS)==(5980,20,2048),'allocation')
    n.setup('portable')
    resource.setrlimit(resource.RLIMIT_CPU,(7200,7200))
    held,probe,schedules,scope=base.inputs(source,pin)
    scope.update(schema='F79-portable-replication-v1',parent=SOURCE,
                 reservation=os.environ['F79_RESERVATION'])
    scope['numerical_profile'].update(nnpack=False,flush_denormal=False,
        clip='fsum',adamw='expression_fp64_numpy_sqrt_fp32_storage')
    schedule=schedules['bind']
    sh=p.digest(scope)
    out=pathlib.Path(out)
    out.mkdir()
    (out/'scope.json').write_text(json.dumps(scope,indent=2))
    (out/'manifest.json').write_bytes(pathlib.Path(source[-2]).read_bytes())
    (out/'replica.json').write_text(json.dumps(dict(replica=replica,scope=sh,optimizer_updates=11960,recovery_updates=40,positions=24576000)))
    ledger=[]
    for arm in ARMS:
        start=time.process_time()
        folder=out/arm
        folder.mkdir()
        m,o=l.init(arm)
        cut=l.d.STEPS-l.d.REPLAY
        trace=[]
        losses=advance(m,o,arm,schedule,0,cut,trace)
        l.old.prev.save(folder/'resume.pt',m,o,arm,cut,sh)
        a=advance(m,o,arm,schedule,cut,l.d.STEPS,trace)
        l.old.prev.save(folder/'checkpoint.pt',m,o,arm,l.d.STEPS,sh)
        rng=torch.get_rng_state()
        z,zo=l.restore(folder/'resume.pt',arm,cut,sh)
        b=advance(z,zo,arm,schedule,cut,l.d.STEPS,trace)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict())
                and torch.equal(rng,torch.get_rng_state()),'recovery')
        require(p.digest(trace[:l.d.STEPS])==scope['traces']['bind'] and trace[l.d.STEPS:]==trace[cut:l.d.STEPS],'trace')
        (folder/'losses.json').write_text(json.dumps(losses+a+b,allow_nan=False))
        (folder/'trace.json').write_bytes(p.canonical(trace))
        save_file(m.state_dict(),str(folder/'weights.safetensors'))
        require(equal(load_file(str(folder/'weights.safetensors')),m.state_dict()),'binary')
        require(len(o.state)==len(list(m.parameters())) and all(st['step'].item()==l.d.STEPS for st in o.state.values()),'optimizer')
        panels=l.old.evaluate(m,arm,held)
        scores=l.structural(m,arm,probe)
        cpu=time.process_time()-start
        require(0<cpu<=1800,'CPU')
        report=dict(arm=arm,scope=sh,parameters=sum(x.numel() for x in m.parameters()),panels=panels,
                    probe_scores=scores,recovery_losses=[a,b],recovery_bit_exact=True,cpu=cpu,promotion=False)
        (folder/'benchmark.json').write_text(json.dumps(report,allow_nan=False))
        ledger.append(dict(arm=arm,primary_updates=5980,replay_updates=20,positions=12288000,cpu=cpu,status='complete'))
        print('F79_RESULT',replica,arm,cpu,{k:v['exact'] for k,v in panels.items()},flush=True)
    (out/'ledger.json').write_text(json.dumps(ledger))

if __name__=='__main__':
    main(*sys.argv[1:])
