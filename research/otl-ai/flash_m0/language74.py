"""F74 equal-capacity mixed receptive-field experiment; research only."""
import json
import pathlib
import resource
import sqlite3
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import language73 as previous
import language71 as prior
import corpus71 as d
import language70 as old
import pairs69 as p
from model import equal,require

ARMS=('context_control_a','context_wide_a','context_control_b','context_wide_b')
SEEDS={a:73031 if a.endswith('_a') else 73067 for a in ARMS}
CORPUS=previous.CORPUS
PARENT='0f6f368666cf3fa5175f16f2a5335c29a9b798fe'
PARENT_AUDIT='90ea050c8e79e82eb8370a15d2d2a60ba0e5c72fd724afbb3e1ebf40285e6a2e'
PARENT_CLOSURE='432560c56ba01bdd414c7d11f8f5aef75686f327eafa44fccedb0ae88bc862c5'
FRESH=previous.FRESH
batch=prior.batch
structural=prior.structural

def budget():
    return dict(d.budget(),arms=list(ARMS))

def inputs(args):
    held,probe,schedules,before=previous.inputs(args)
    require(before['fresh']['digest']=='17bd772c3548b52acb37a1a0597cd07be6cffa24aa63f7cff6de5680ee13c169' and before['fresh']['count']==360,'historical fresh panel')
    scope=dict(before,schema='F74-mixed-receptive-field-v1',parent=PARENT,parent_audit=PARENT_AUDIT,
               parent_closure=PARENT_CLOSURE,seeds=SEEDS,work=budget(),
               objectives={'control':'F71 binding','wide':'F71 binding'},
               architecture={'control':'64 contiguous five-token channels','wide':'32 contiguous five-token channels + 32 dilation-two five-tap channels spanning nine tokens'},
               parameters=329977)
    return held,probe,schedules,scope

class MixedContextConv(nn.Conv1d):
    """Exactly the same learned weights; half the channels see offsets +/-4."""
    def forward(self,x):
        a=F.conv1d(x,self.weight[:32],self.bias[:32],padding=2)
        b=F.conv1d(x,self.weight[32:],self.bias[32:],padding=4,dilation=2)
        return torch.cat((a,b),1)

def init(arm):
    require(arm in ARMS,'arm')
    torch.manual_seed(SEEDS[arm])
    m=prior.BindingNet()
    if '_wide_' in arm:
        original=m.local
        # Construction must not advance the matched seed's dropout RNG.
        with torch.random.fork_rng(devices=[]):
            replacement=MixedContextConv(original.in_channels,original.out_channels,5,padding=2)
        replacement.load_state_dict(original.state_dict())
        m.local=replacement
    require(sum(w.numel() for w in m.parameters())==329977,'capacity')
    return m,torch.optim.AdamW(m.parameters(),lr=.00085,foreach=False)

def objective(m,rows,x,targets,arm):
    require(arm in ARMS,'arm')
    return prior.objective(m,rows,x,targets)

def preflight(*args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    held,probe,schedules,scope=inputs(args)
    for arm in ARMS:
        m,o=init(arm)
        schedule=schedules['bind']
        for step in (0,d.SLOTS[0]):
            rows=schedule[step]
            x,t=batch(rows,arm.startswith('context'),True)
            loss=objective(m,rows,x,t,arm)
            require(torch.isfinite(loss).item(),'loss')
            loss.backward()
            require(all(w.grad is not None for w in m.parameters()),'preflight optimizer coverage')
            nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            o.zero_grad(set_to_none=True)
        old.evaluate(m,arm,held)
        require(len(structural(m,arm,probe))==len(probe),'probe')
    print('F74_READY',scope,flush=True)


def advance(m,o,arm,batches,start,end,trace):
    m.train()
    losses=[]
    for i in range(start,end):
        rows=batches[i]
        x,t=batch(rows,arm.startswith('context'),True)
        require(len(rows)==8 and 2*x[0].numel()<=d.POSITIONS,'position cap')
        trace.append(p.trace(rows))
        o.zero_grad(set_to_none=True)
        loss=objective(m,rows,x,t,arm)
        require(bool(torch.isfinite(loss)),'loss')
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        o.step()
        losses.append(float(loss.detach()))
    return losses


def restore(path,arm,step,scope):
    state=torch.load(path,map_location='cpu',weights_only=True)
    require((state['arm'],state['step'],state['scope'])==(arm,step,scope),'snapshot')
    m,o=init(arm)
    m.load_state_dict(state['model'])
    o.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng'])
    return m,o


def reserve(db,arm):
    with db:
        db.execute('BEGIN IMMEDIATE')
        rows=db.execute('SELECT arm,status,cpu FROM work ORDER BY rowid').fetchall()
        require(len(rows)<4 and arm==ARMS[len(rows)] and
                all(a==ARMS[i] and s=='complete' and 0<t<=1800 for i,(a,s,t) in enumerate(rows)),
                'reservation conflict')
        require(sum(r[2] for r in rows)+1800<=budget()['cpu_cap_seconds'],'CPU')
        db.execute('INSERT INTO work VALUES(?,?,?,?,?,?)',(arm,d.STEPS,d.REPLAY,(d.STEPS+d.REPLAY)*d.POSITIONS,1800,'reserved'))


def main(*args):
    *source,out=args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    resource.setrlimit(resource.RLIMIT_CPU,(7200,7200))
    rows,probe,schedules,scope=inputs(source)
    out=pathlib.Path(out)
    out.mkdir()
    (out/'scope.json').write_text(json.dumps(scope,indent=2))
    (out/'manifest.json').write_bytes(pathlib.Path(source[-2]).read_bytes())
    sh=p.digest(scope)
    db=old.prev.old.l.ledger_open(out/'ledger.sqlite')
    for arm in ARMS:
        mode='bind'
        schedule=schedules[mode]
        reserve(db,arm)
        start=time.process_time()
        folder=out/arm
        folder.mkdir()
        m,o=init(arm)
        cut=d.STEPS-d.REPLAY
        trace=[]
        advance(m,o,arm,schedule,0,cut,trace)
        old.prev.save(folder/'resume.pt',m,o,arm,cut,sh)
        a=advance(m,o,arm,schedule,cut,d.STEPS,trace)
        old.prev.save(folder/'checkpoint.pt',m,o,arm,d.STEPS,sh)
        rng=torch.get_rng_state()
        z,zo=restore(folder/'resume.pt',arm,cut,sh)
        b=advance(z,zo,arm,schedule,cut,d.STEPS,trace)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict())
                and torch.equal(rng,torch.get_rng_state()),'recovery')
        require(p.digest(trace[:d.STEPS])==scope['traces'][mode] and trace[d.STEPS:]==trace[cut:d.STEPS],'trace')
        (folder/'trace.json').write_bytes(p.canonical(trace))
        save_file(m.state_dict(),str(folder/'weights.safetensors'))
        require(equal(load_file(str(folder/'weights.safetensors')),m.state_dict()),'binary')
        require(len(o.state)==len(list(m.parameters())) and all(st['step'].item()==d.STEPS for st in o.state.values()),'optimizer count')
        panels=old.evaluate(m,arm,rows)
        scores=structural(m,arm,probe)
        cpu=time.process_time()-start
        require(0<cpu<=1800,'CPU')
        report=dict(arm=arm,scope=sh,parameters=sum(x.numel() for x in m.parameters()),panels=panels,
                    probe_scores=scores,recovery_losses=[a,b],recovery_bit_exact=True,cpu=cpu,promotion=False)
        (folder/'benchmark.json').write_text(json.dumps(report,allow_nan=False))
        with db:
            require(db.execute("UPDATE work SET cpu=?,status='complete' WHERE arm=? AND status='reserved'",
                               (cpu,arm)).rowcount==1,'ledger')
        print('F74_RESULT',arm,cpu,{k:v['exact'] for k,v in panels.items()},flush=True)
    db.row_factory=sqlite3.Row
    ledger=[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')]
    db.close()
    (out/'ledger.json').write_text(json.dumps(ledger))


if __name__=='__main__':
    main(*sys.argv[1:])
