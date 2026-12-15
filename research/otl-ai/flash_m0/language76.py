"""F76 two seeds replicated on two separate runners; no architectural changes."""
import json
import os
import pathlib
import resource
import sqlite3
import sys
import time
import torch
from safetensors.torch import save_file,load_file
import language75 as l
import panel76 as panel
import pairs69 as p
from model import equal,require

ARMS=('context_control_a','context_control_b')
WORK=dict(replicas=['a','b'],arms=list(ARMS),primary=23920,replay=80,positions=49152000,
          positions_per_update=2048,cpu_cap_seconds=43200)
PARENT='0b043d84657bf6af178d3bcb7e6bb69b1919112e'
def controlled():
    require(os.environ.get('ATEN_CPU_CAPABILITY')=='default' and os.environ.get('MKL_CBWR')=='COMPATIBLE','controlled environment')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled=False
    require(torch.backends.cpu.get_cpu_capability()=='DEFAULT','dispatch')

def inputs(args,pin):
    held,probe,schedules,old,rows,manifest=panel.reconstruct(args)
    require(manifest==json.loads(pathlib.Path(pin).read_bytes()),'immutable evaluation panel')
    held[panel.KEY]=rows
    scope=dict(old,schema='F76-controlled-replication-v1',parent=PARENT,work=WORK,
               seeds={a:l.SEEDS[a] for a in ARMS},fresh76=manifest,
               numerical_profile=dict(aten='default',mkl='COMPATIBLE',mkldnn=False,threads=1,interop=1),
               objectives={'control':'F71 binding'},architecture={'control':'exact unique anchors only'})
    return held,probe,schedules,scope

def main(*args):
    *source,pin,replica,out=args
    require(replica in WORK['replicas'],'replica')
    controlled()
    resource.setrlimit(resource.RLIMIT_CPU,(7200,7200))
    held,probe,schedules,scope=inputs(source,pin)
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
        l.advance(m,o,arm,schedule,0,cut,trace)
        l.old.prev.save(folder/'resume.pt',m,o,arm,cut,sh)
        a=l.advance(m,o,arm,schedule,cut,l.d.STEPS,trace)
        l.old.prev.save(folder/'checkpoint.pt',m,o,arm,l.d.STEPS,sh)
        rng=torch.get_rng_state()
        z,zo=l.restore(folder/'resume.pt',arm,cut,sh)
        b=l.advance(z,zo,arm,schedule,cut,l.d.STEPS,trace)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict())
                and torch.equal(rng,torch.get_rng_state()),'recovery')
        require(p.digest(trace[:l.d.STEPS])==scope['traces']['bind'] and trace[l.d.STEPS:]==trace[cut:l.d.STEPS],'trace')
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
        print('F76_RESULT',replica,arm,cpu,{k:v['exact'] for k,v in panels.items()},flush=True)
    (out/'ledger.json').write_text(json.dumps(ledger))

if __name__=='__main__':
    main(*sys.argv[1:])
