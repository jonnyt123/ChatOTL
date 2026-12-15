"""F71 learned grammatical role alignment and structural ranking. No route head."""
import json
import math
import pathlib
import resource
import sys
import time
import sqlite3
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file

import corpus71 as d
import language70 as old
import pairs69 as p
from model import equal,require

CORPUS='530e618006e7a8acafcda8115013eed695d1f2d47d2b8ee41345a2dd1429ecfa'
TRIPLES='snli/contrast_dev'
batch=old.batch


def comparison(z,i,split):
    require(z['split']==split and z['source'] in ('mnli','snli'),'binding provenance')
    require(z['b']!=z['foil'] and sorted(p.words(z['b']))==sorted(p.words(z['foil'])),'matched bag')
    # The labels refer solely to preservation of the source binding.
    return [dict(source='binding',group='',split=split,index=2*i+j,a=z['a'],b=z[k],label=j)
            for j,k in enumerate(('b','foil'))]


def bind_schedule(batches,exercises):
    require(len(batches)==d.STEPS and len(exercises)*2>=len(d.SLOTS),'schedule')
    out=list(batches)
    for i,step in enumerate(d.SLOTS):
        j=i%len(exercises)
        out[step]=[*batches[step][:6],*comparison(exercises[j],j,'train')]
    return out


def inputs(args):
    *prior,local,pin=args
    root=pathlib.Path(local)
    require(d.c.filehash(root/'manifest.json')==d.c.filehash(pin)==CORPUS,'binding manifest')
    manifest=json.loads(pathlib.Path(pin).read_bytes())
    require(manifest['parent_audit']==d.AUDIT and manifest['budget']==d.budget(),'parent')
    data=json.loads((root/'local.json').read_bytes())
    require(p.digest(list(map(d.identity,data['exercises'])))==manifest['train_digest'] and
            list(map(d.identity,data['probe']))==manifest['probe'] and
            [d.c.row_manifest(z) for z in data['test']]==manifest['triplets'],'new identities')
    held,batches,parent=old.inputs(prior)
    test=data['test']
    require(all(z['source']=='snli' and z['split']=='validation' for z in test),'dev source')
    require(len(test)%3==0 and all(len({z['a'] for z in test[i:i+3]})==1 and
            [z['label'] for z in test[i:i+3]]==[0,1,2] for i in range(0,len(test),3)),'triplets')
    held[TRIPLES]=test
    probe=[row for i,z in enumerate(data['probe']) for row in comparison(z,i,'validation')]
    schedules={'pair':batches,'bind':bind_schedule(batches,data['exercises'])}
    excluded,groups=d.c.quarantine(z for g in [*held.values(),probe] for z in g)
    for schedule in schedules.values():
        require(all(z['split']=='train' and z['source'] in ('snli','mnli','paws','binding')
                    for rows in schedule for z in rows),'source')
        active,training_groups=d.c.quarantine(z for g in schedule for z in g)
        require(not active&excluded and not groups&training_groups,'isolation')
    digests={mode:p.digest(list(map(p.trace,q))) for mode,q in schedules.items()}
    require(digests['pair']==parent['trace_sha256'],'natural schedule')
    scope=dict(schema='F71-binding-v1',manifest=CORPUS,work=d.budget(),parent=d.CLOSURE,
               seed=71031,traces=digests,route_updates=0,training_admission=0,
               final_evaluation_admission=0,promotion=False)
    return held,probe,schedules,scope


def relations(prob,align):
    # Factor each exact lexical link by its predicted role on either side.
    # Soft predicate mass to the left and right distinguishes direction.
    other=(torch.arange(len(prob))^1)[:,None]
    valid=align.ge(0).unsqueeze(-1)
    j=align.clamp_min(0)
    mate=prob[other,j]*valid
    joint=(prob.unsqueeze(-1)*mate.unsqueeze(-2)).flatten(2)
    verb=(prob[:,:,3:4]*mate[:,:,3:4])
    prefix=verb.cumsum(1)
    orientation=torch.cat((prefix-verb,prefix[:,-1:]-prefix),-1)
    paired=orientation[other,j]
    direction=(orientation.unsqueeze(-1)*paired.unsqueeze(-2)).flatten(2)*valid
    return torch.cat((joint,direction),-1)


class BindingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.word=nn.Embedding(p.VOCAB+1,32,padding_idx=0)
        self.local=nn.Conv1d(32+p.DIM,64,5,padding=2)
        self.tag=nn.Linear(64,4)
        self.compare=nn.Linear(64*3+12+p.DIM+20,48)
        self.shared=nn.Sequential(nn.Linear(384+40,96),nn.GELU(),nn.Dropout(.15))
        self.nli=nn.Linear(96,3)
        self.paraphrase=nn.Linear(96,2)

    def forward(self,ids,flags,align):
        mask=ids.ne(0).unsqueeze(-1)
        x=torch.cat((self.word(ids),flags),-1)
        h=F.gelu(self.local(x.transpose(1,2)).transpose(1,2))
        tags=self.tag(h)
        prob=tags.softmax(-1)
        other=(torch.arange(len(ids))^1)[:,None]
        j=align.clamp_min(0)
        valid=align.ge(0).unsqueeze(-1)
        partner=h[other,j]*valid
        aligned=prob[other,j]*valid
        rel=relations(prob,align)
        v=F.gelu(self.compare(torch.cat((h,partner,(h-partner).abs(),prob,aligned,
                                       (prob-aligned).abs(),flags,rel),-1)))
        pooled=torch.cat(((v*mask).sum(1)/mask.sum(1),v.masked_fill(~mask,-1e4).amax(1)),1)
        a,b=pooled[::2],pooled[1::2]
        r=rel.amax(1)
        z=self.shared(torch.cat((a,b,(a-b).abs(),a*b,r[::2],r[1::2]),1))
        n=self.nli(z)
        logp=torch.cat((F.logsigmoid(n[:,:1]),F.logsigmoid(-n[:,:1])+n[:,1:].log_softmax(1)),1)
        return logp,self.paraphrase(z),tags


def init(arm):
    require(arm in d.ARMS,'arm')
    torch.manual_seed(71031)
    m=BindingNet()
    return m,torch.optim.AdamW(m.parameters(),lr=.00085,foreach=False)


def support(logp):
    return logp[:,0]-logp[:,1:].logsumexp(1)


def objective(m,rows,x,targets):
    n,s,tags=m(*x)
    y=torch.tensor([z['label'] for z in rows])
    loss=F.nll_loss(n[:6],y[:6])
    if rows[6]['source']=='binding':
        # Binary structural supervision of the shared support score. No
        # fabricated neutral or contradiction label for the exchanged clause.
        # Both heads must rank preserved roles above exchanged roles. No
        # PAWS class is assigned. Every optimizer tensor receives a gradient.
        similarity=s[6:,1]-s[6:,0]
        loss=loss+.12*F.softplus(1+similarity[1]-similarity[0])
        a,b=support(n[6:]).unbind()
        loss=loss+.35*(F.softplus(-a)+F.softplus(b)+F.softplus(1.5+b-a))
    else:
        loss=loss+F.cross_entropy(s[6:],y[6:])
    if targets.ne(-100).any():
        loss=loss+.18*F.cross_entropy(tags.flatten(0,1),targets.flatten(),weight=tags.new_tensor([.25,1.,1.,1.]))
    for off in (0,3):
        if rows[off+1]['a']==rows[off+2]['a']:
            contrast=n[off+1:off+3,1]-n[off+1:off+3,2]
            loss=loss+.15*F.softplus(1-contrast[0]+contrast[1])
    return loss


@torch.inference_mode()
def structural(m,arm,probe):
    m.eval()
    values=[]
    for i in range(0,len(probe),32):
        rows=probe[i:i+32]
        n=m(*batch(rows,arm.startswith('context'))[0])[0]
        values.extend(support(n).tolist())
    return values


def preflight(*args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    held,probe,schedules,scope=inputs(args)
    for arm in d.ARMS:
        m,o=init(arm)
        schedule=schedules[arm.split('_')[1]]
        for step in (0,d.SLOTS[0]):
            rows=schedule[step]
            x,t=batch(rows,arm.startswith('context'),True)
            loss=objective(m,rows,x,t)
            require(torch.isfinite(loss).item(),'loss')
            loss.backward()
            require(all(w.grad is not None for w in m.parameters()),'preflight optimizer coverage')
            nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            o.zero_grad(set_to_none=True)
        old.evaluate(m,arm,held)
        require(len(structural(m,arm,probe))==len(probe),'probe')
    print('F71_READY',scope,flush=True)


def advance(m,o,arm,batches,start,end,trace):
    m.train()
    losses=[]
    for i in range(start,end):
        rows=batches[i]
        x,t=batch(rows,arm.startswith('context'),True)
        require(len(rows)==8 and 2*x[0].numel()<=d.POSITIONS,'position cap')
        trace.append(p.trace(rows))
        o.zero_grad(set_to_none=True)
        loss=objective(m,rows,x,t)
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
        require(len(rows)<4 and arm==d.ARMS[len(rows)] and
                all(a==d.ARMS[i] and s=='complete' and 0<t<=1800 for i,(a,s,t) in enumerate(rows)),
                'reservation conflict')
        require(sum(r[2] for r in rows)+1800<=d.budget()['cpu_cap_seconds'],'CPU')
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
    for arm in d.ARMS:
        mode=arm.split('_')[1]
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
        print('F71_RESULT',arm,cpu,{k:v['exact'] for k,v in panels.items()},flush=True)
    db.row_factory=sqlite3.Row
    ledger=[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')]
    db.close()
    (out/'ledger.json').write_text(json.dumps(ledger))


if __name__=='__main__':
    main(*sys.argv[1:])
