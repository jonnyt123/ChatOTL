"""F72 matched role-binding controls and balanced evidence-margin research."""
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
import language71 as prior
import corpus71 as d
import language70 as old
import pairs69 as p
from model import equal,require

ARMS=('lexical_control','context_control','lexical_margin','context_margin')
SEED=72031
CORPUS=prior.CORPUS
PARENT='aaf851c621e8d2314fabccee350aba20c798e6da'
PARENT_AUDIT='e075ffa6c32f187faeaba3f126ca296f2405c49f09a2a07ffb14601b3da1dc1c'
batch=prior.batch
structural=prior.structural

def budget():
    b=d.budget()
    return dict(b,arms=list(ARMS))

def inputs(args):
    held,probe,schedules,previous=prior.inputs(args)
    schedule=schedules['bind']
    scope=dict(schema='F72-evidence-margin-v1',manifest=CORPUS,work=budget(),
               parent=PARENT,parent_audit=PARENT_AUDIT,seed=SEED,
               traces={'bind':previous['traces']['bind']},
               objectives={'control':'F71 binding','margin':'F71 binding + balanced gold evidence margin'},
               route_updates=0,training_admission=0,final_evaluation_admission=0,promotion=False)
    return held,probe,{'bind':schedule},scope

def init(arm):
    require(arm in ARMS,'arm')
    torch.manual_seed(SEED)
    m=prior.BindingNet()
    return m,torch.optim.AdamW(m.parameters(),lr=.00085,foreach=False)

def evidence_margin(n,rows):
    """Human NLI labels only; balance positive and negative groups separately.
    For non-entailment demand the actual gold class beat entailment, not
    merely the sum of neutral and contradiction probabilities.
    """
    require(len(rows)==6 and [z['label'] for z in rows]==[0,1,2,0,1,2]
            and all(z['split']=='train' and z['source'] in ('snli','mnli') for z in rows),'natural supervision')
    y=torch.tensor([z['label'] for z in rows],device=n.device)
    w=n.new_tensor([1.5 if p.overlap(z)>=.8 else 1. for z in rows])
    pos=y.eq(0)
    # All examples use the existing human labels, never structural foil labels.
    positive=F.softplus(.75-prior.support(n[pos]))
    negative=F.softplus(.75+n[~pos,0]-n[~pos,y[~pos]])
    return .5*((positive*w[pos]).sum()/w[pos].sum()+
               (negative*w[~pos]).sum()/w[~pos].sum())

def objective(m,rows,x,targets,arm):
    require(arm in ARMS,'arm')
    # One forward pass in both arms: same RNG consumption and compute path.
    n,s,tags=m(*x)
    y=torch.tensor([z['label'] for z in rows])
    loss=F.nll_loss(n[:6],y[:6])
    if rows[6]['source']=='binding':
        similarity=s[6:,1]-s[6:,0]
        loss=loss+.12*F.softplus(1+similarity[1]-similarity[0])
        a,b=prior.support(n[6:]).unbind()
        loss=loss+.35*(F.softplus(-a)+F.softplus(b)+F.softplus(1.5+b-a))
    else:
        loss=loss+F.cross_entropy(s[6:],y[6:])
    if targets.ne(-100).any():
        loss=loss+.18*F.cross_entropy(tags.flatten(0,1),targets.flatten(),weight=tags.new_tensor([.25,1.,1.,1.]))
    for off in (0,3):
        if rows[off+1]['a']==rows[off+2]['a']:
            contrast=n[off+1:off+3,1]-n[off+1:off+3,2]
            loss=loss+.15*F.softplus(1-contrast[0]+contrast[1])
    if arm.endswith('margin'):
        loss=loss+.35*evidence_margin(n[:6],rows[:6])
    return loss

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
    print('F72_READY',scope,flush=True)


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
    (out/'manifest.json').write_bytes(pathlib.Path(source[-1]).read_bytes())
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
        print('F72_RESULT',arm,cpu,{k:v['exact'] for k,v in panels.items()},flush=True)
    db.row_factory=sqlite3.Row
    ledger=[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')]
    db.close()
    (out/'ledger.json').write_text(json.dumps(ledger))


if __name__=='__main__':
    main(*sys.argv[1:])
