"""F73 two-seed matched-premise contrastive learning. Research only."""
import collections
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
import corpus70 as c70
import pairs69 as p
from model import equal,require

ARMS=('context_control_a','context_contrast_a','context_control_b','context_contrast_b')
SEEDS={a:73031 if a.endswith('_a') else 73067 for a in ARMS}
CORPUS=prior.CORPUS
PARENT='0c5f38d1554cc3046bdef2e1b784e45c38291718'
PARENT_AUDIT='251c24d654b84c774907881ff09f6c3c224218f08680eeab4131a8bfcba78fcc'
PARENT_CLOSURE='1c819068e27d4005529299a69aea866d337be6989ffdf51ca2685c9fb9ea0479'
FRESH='snli/fresh73_dev'
batch=prior.batch
structural=prior.structural

def budget():
    return dict(d.budget(),arms=list(ARMS))

def fresh_panel(rows,block,cap=120):
    groups=collections.defaultdict(dict)
    for z in rows:
        require(z['source']=='snli' and z['split']=='validation','fresh source')
        if z['label'] in (0,1,2) and d.c.eligible(z) and not block.excludes(z):
            groups[(z['group'],z['a'])].setdefault(z['label'],z)
    candidates=[list(g.values()) for g in groups.values() if len(g)==3]
    candidates.sort(key=lambda g:p.digest(['F73-fresh-v1',g[0]['group'],g[0]['a']]))
    chosen=[]
    for g in candidates:
        g.sort(key=lambda z:z['label'])
        if len({d.c.sentkey(z['b']) for z in g})!=3 or any(block.excludes(z) for z in g):
            continue
        chosen.extend(g)
        block.add(g)
        if len(chosen)==3*cap:
            break
    return chosen

def fresh_inputs(args,cache,held,probe,schedule):
    import router66
    import challenge66
    block=c70.Block()
    a,b=router66.training()
    for z in a+b+router66.fixtures()+challenge66.fixtures():
        block.add_text(z['text'])
    for i in (4,6):
        for rows in json.loads((pathlib.Path(args[i])/'local-pairs.json').read_bytes()).values():
            block.add(rows)
    for rows in held.values():
        block.add(rows)
    block.add(probe)
    # Include even unscheduled approved rows and all original exercise sources.
    data=json.loads((pathlib.Path(args[-4])/'local.json').read_bytes())
    for rows in data['training'].values():
        block.add(rows)
    data=json.loads((pathlib.Path(args[-2])/'local.json').read_bytes())
    for z in data['exercises']+data['probe']:
        block.add([z,dict(z,b=z['foil'])])
    # Add exact scheduled rows including normalized structural foils.
    for rows in schedule:
        block.add(rows)
    result=fresh_panel(d.c.snli_rows(pathlib.Path(cache)/'snli.zip','validation'),block)
    require(32<=len(result)//3<=120 and len(result)%3==0,'fresh triplet coverage')
    return result

def inputs(args):
    *prior_args,cache=args
    held,probe,schedules,previous=prior.inputs(prior_args)
    schedule=schedules['bind']
    held[FRESH]=fresh_inputs(prior_args,cache,held,probe,schedule)
    fresh=[d.c.row_manifest(z) for z in held[FRESH]]
    counts={s:sum(len({z['a'] for z in rows[off:off+3]})==1 for rows in schedule)
            for s,off in [('snli',0),('mnli',3)]}
    require(all(n>=500 for n in counts.values()),'matched supervision coverage')
    scope=dict(schema='F73-matched-premise-v1',manifest=CORPUS,work=budget(),
               parent=PARENT,parent_audit=PARENT_AUDIT,parent_closure=PARENT_CLOSURE,seeds=SEEDS,
               traces={'bind':previous['traces']['bind']},matched_training_triplets=counts,
               fresh=dict(source='snli/validation',count=len(fresh),identities=fresh,digest=p.digest(fresh)),
               objectives={'control':'F71 binding','contrast':'F71 binding + same-premise cross-hypothesis ranking'},
               route_updates=0,training_admission=0,final_evaluation_admission=0,promotion=False)
    return held,probe,{'bind':schedule},scope

def init(arm):
    require(arm in ARMS,'arm')
    torch.manual_seed(SEEDS[arm])
    m=prior.BindingNet()
    return m,torch.optim.AdamW(m.parameters(),lr=.00085,foreach=False)

def matched_contrast(n,rows):
    require(n.shape==(6,3) and len(rows)==6,'contrast shape')
    loss=[]
    for off,source in ((0,'snli'),(3,'mnli')):
        group=rows[off:off+3]
        require([z['label'] for z in group]==[0,1,2] and
                all(z['source']==source and z['split']=='train' for z in group),'human train labels')
        if len({z['a'] for z in group})==1:
            # Each class ranks its own human-labeled hypothesis above the
            # other two for the same premise. No cross-premise ranking.
            loss.append(F.cross_entropy(n[off:off+3].T,torch.arange(3,device=n.device)))
    return torch.stack(loss).mean() if loss else n.sum()*0.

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
    if '_contrast_' in arm:
        loss=loss+.25*matched_contrast(n[:6],rows[:6])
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
    print('F73_READY',scope,flush=True)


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
        print('F73_RESULT',arm,cpu,{k:v['exact'] for k,v in panels.items()},flush=True)
    db.row_factory=sqlite3.Row
    ledger=[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')]
    db.close()
    (out/'ledger.json').write_text(json.dumps(ledger))


if __name__=='__main__':
    main(*sys.argv[1:])
