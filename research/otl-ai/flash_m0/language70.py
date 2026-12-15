"""F70 controlled NLI and paraphrase research. No route head or dialogue."""
import json
import math
import pathlib
import resource
import sqlite3
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from model import require,equal
import corpus70 as d
import pairs69 as p
import language69 as prev

CORPUS='74b88b72ca5dddfee2ec0c9844df27f08b79f8412d5772f4d659e0c6dc2ec2c3'
EXTRA=('snli/hard_test','paws/crossing_test')


def validate_training(local,manifest):
    training=local['training']
    require(set(training)==set(d.SOURCES),'train sources')
    lookup={}
    for s,group in training.items():
        ids=[dict(d.c.row_manifest(z),genre=z.get('genre',''),roles=z.get('roles')) for z in group]
        require(p.digest(ids)==manifest['identities'][s],'training identity or parse')
        lookup[s]={z['index']:z for z in group}
        require(len(lookup[s])==len(group) and all(d.allowed(z,s,'train') for z in group),'source scope')
    plan=local['schedule']
    require(len(plan)==d.STEPS and p.digest(plan)==manifest['schedule_sha256'],'plan')
    batches=[]
    for rec in plan:
        ids=rec['ids']
        require(len(ids)==8 and len(rec['strata'])==3,'planned batch')
        batch=[]
        for s,stratum,part in zip(d.SOURCES,rec['strata'],(ids[:3],ids[3:6],ids[6:]),strict=True):
            g=[lookup[s][idx] for idx in part]
            require([z['label'] for z in g]==list(range(len(g))),'class schedule')
            if s!='paws':
                require(stratum in ('matched','ordinary','high','full'),'stratum')
                if stratum=='matched':
                    require(len({z['a'] for z in g})==1,'same premise')
                for z in g:
                    ratio=p.overlap(z)
                    expected='full' if ratio==1 else 'high' if ratio>=.8 else 'ordinary'
                    require(expected==('ordinary' if stratum=='matched' else stratum),'overlap')
            batch.extend(g)
        batches.append(batch)
    return batches


def inputs(args):
    *prior,corpus,retained=args
    root=pathlib.Path(corpus)
    require(d.c.filehash(retained)==CORPUS and d.c.filehash(root/'manifest.json')==CORPUS,'corpus pin')
    manifest=json.loads(pathlib.Path(retained).read_bytes())
    require(manifest['budget']==d.budget() and manifest['parent_audit']==d.AUDIT,'scope')
    # Authenticate historical corpora, frozen parents and all seven old panels.
    rows,_,_=prev.inputs(prior)
    local=json.loads((root/'local.json').read_bytes())
    batches=validate_training(local,manifest)
    held={k:rows[k] for k in prev.PANEL}
    for key in EXTRA:
        s=key.split('/')[0]
        g=local['fresh'][s]
        require([d.c.row_manifest(z) for z in g]==manifest['fresh'][s] and
                all(d.allowed(z,s,'test') for z in g),'new test identities')
        held[key]=g
    used,groups=d.c.quarantine(z for group in held.values() for z in group)
    seen,train_groups=d.c.quarantine(z for group in local['training'].values() for z in group)
    require(not used&seen and not train_groups&groups,'cross-panel isolation')
    scope=dict(schema='F70-roles-v1',manifest=CORPUS,parent=d.CLOSURE,work=d.budget(),
               trace_sha256=p.digest(list(map(p.trace,batches))),seed=70031,
               positions='two passes x two 64-word buffers x eight pairs; both strings <=128 UTF-8 bytes',
               route_updates=0,training_admission=0,final_evaluation_admission=0,promotion=False)
    return held,batches,scope


def encode(row,context,train):
    # Parse metadata is an auxiliary target only. Pair features depend solely
    # on the two strings. Sort the lexical control before any alignment.
    w=[p.words(row[k]) for k in ('a','b')]
    tags=row.get('roles',[None,None]) if train else [None,None]
    targets=[]
    for j,t in enumerate(w):
        y=tags[j] if tags[j] is not None else [-100]*len(t)
        require(len(t)==len(y)<=d.WIDTH,'no truncation')
        order=range(len(t)) if context else sorted(range(len(t)),key=t.__getitem__)
        w[j]=[t[i] for i in order]
        targets.append([y[i] for i in order])
    for j in range(2):
        a,b=w[j],w[1-j]
        ids,flags=p.view(a,b,context)
        alignment=[b.index(t) if a.count(t)==b.count(t)==1 else -1 for t in a]
        yield ids,flags,alignment,targets[j]


def batch(rows,context,train=False):
    seq=[x for z in rows for x in encode(z,context,train)]
    width=max(len(x[0]) for x in seq)
    require(width<=64,'width')
    def padded(i,pad,kind=torch.long):
        return torch.tensor([x[i]+[pad]*(width-len(x[i])) for x in seq],dtype=kind)
    return (padded(0,0),padded(1,[0.]*p.DIM,torch.float32),padded(2,-1)),padded(3,-100)


class RoleNet(nn.Module):
    def __init__(self,split):
        super().__init__()
        self.split=split
        self.word=nn.Embedding(p.VOCAB+1,32,padding_idx=0)
        self.local=nn.Conv1d(32+p.DIM,64,5,padding=2)
        self.tag=nn.Linear(64,4)
        self.compare=nn.Linear(64*3+12+p.DIM,48)
        self.shared=nn.Sequential(nn.Linear(384,96),nn.GELU(),nn.Dropout(.2))
        self.nli=nn.Linear(96,3)
        self.paraphrase=nn.Linear(96,2)

    def forward(self,ids,flags,align):
        mask=ids.ne(0).unsqueeze(-1)
        x=torch.cat((self.word(ids),flags),-1)
        h=F.gelu(self.local(x.transpose(1,2)).transpose(1,2))
        tags=self.tag(h)
        prob=tags.softmax(-1)
        # Compare each uniquely matched token in its two local contexts.
        # Unmatched tokens carry zero aligned state, including padding.
        other=(torch.arange(len(ids))^1)[:,None]
        j=align.clamp_min(0)
        valid=align.ge(0).unsqueeze(-1)
        partner=h[other,j]*valid
        aligned=prob[other,j]*valid
        features=torch.cat((h,partner,(h-partner).abs(),prob,aligned,
                            (prob-aligned).abs(),flags),-1)
        v=F.gelu(self.compare(features))
        pooled=torch.cat(((v*mask).sum(1)/mask.sum(1),v.masked_fill(~mask,-1e4).amax(1)),1)
        a,b=pooled[::2],pooled[1::2]
        z=self.shared(torch.cat((a,b,(a-b).abs(),a*b),1))
        n=self.nli(z)
        if self.split:
            # P(entails), P(other)*P(neutral|other), P(other)*P(contradiction|other).
            n=torch.cat((F.logsigmoid(n[:,:1]),F.logsigmoid(-n[:,:1])+n[:,1:].log_softmax(1)),1)
        return n,self.paraphrase(z),tags


def init(arm):
    require(arm in d.ARMS,'unknown arm')
    torch.manual_seed(70031)
    m=RoleNet(arm.endswith('split'))
    return m,torch.optim.AdamW(m.parameters(),lr=.00085,foreach=False)


def objective(m,rows,x,targets):
    n,s,tags=m(*x)
    y=torch.tensor([z['label'] for z in rows])
    loss=F.cross_entropy(n[:6],y[:6])+F.cross_entropy(s[6:],y[6:])
    if targets.ne(-100).any():
        loss=loss+.18*F.cross_entropy(tags.flatten(0,1),targets.flatten(),
                                     weight=tags.new_tensor([.25,1.,1.,1.]))
    if m.split:
        # Only compare a neutral and contradiction when the premise matches.
        # Equal weighting prevents a default bias toward contradiction.
        for off in (0,3):
            if rows[off+1]['a']==rows[off+2]['a']:
                contrast=n[off+1:off+3,1]-n[off+1:off+3,2]
                loss=loss+.15*F.softplus(1-contrast[0]+contrast[1])
    return loss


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


def preflight(*args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    held,batches,scope=inputs(args)
    for arm in d.ARMS:
        m,_=init(arm)
        x,t=batch(batches[0],arm.startswith('context'),True)
        loss=objective(m,batches[0],x,t)
        require(torch.isfinite(loss).item(),'preflight loss')
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        evaluate(m,arm,held)
    print('F70_READY',scope,flush=True)


@torch.inference_mode()
def evaluate(m,arm,rows):
    m.eval()
    context=arm.startswith('context')
    panels={}
    for key,data in rows.items():
        size=len(data)
        hans=key.startswith('hans')
        task=int(key.startswith('paws'))
        n=2 if task or hans else 3
        matrix=[[0]*n for _ in range(n)]
        predictions=[]
        groups={}
        delta=0.
        agree=0
        nll=0.
        for start in range(0,size,32):
            group=data[start:start+32]
            logits=m(*batch(group,context)[0])[task]
            if not start:
                single=torch.cat([m(*batch([z],context)[0])[task] for z in group])
                delta=float((logits-single).abs().max())
                agree=int((logits.argmax(1)==single.argmax(1)).sum())
            scores=logits.log_softmax(1)
            if hans:
                scores=torch.stack((scores[:,0],scores[:,1:].logsumexp(1)),1)
            for row,k,prob in zip(group,logits.argmax(1).tolist(),scores,strict=True):
                if hans:k=int(k!=0)
                y=row['label']
                nll-=float(prob[y])
                matrix[y][k]+=1
                predictions.append([row['index'],y,k])
                name='/'.join([row.get('genre') or row['source'],prev.old.overlap(row),str(y)])
                g=groups.setdefault(name,[0,0])
                g[0]+=1
                g[1]+=int(k==y)
        require(math.isfinite(nll) and delta<=2e-5 and agree==32,'FP32 parity')
        panels[key]=dict(count=size,exact=sum(matrix[j][j] for j in range(n)),confusion=matrix,
                         groups=groups,nll=nll/size,predictions=predictions,max_delta=delta,agreement=agree)
    return panels


def main(*args):
    *source,out=args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    resource.setrlimit(resource.RLIMIT_CPU,(7200,7200))
    rows,schedule,scope=inputs(source)
    out=pathlib.Path(out)
    out.mkdir()
    (out/'scope.json').write_text(json.dumps(scope,indent=2))
    (out/'manifest.json').write_bytes(pathlib.Path(source[-1]).read_bytes())
    sh=p.digest(scope)
    db=prev.old.l.ledger_open(out/'ledger.sqlite')
    for arm in d.ARMS:
        reserve(db,arm)
        start=time.process_time()
        folder=out/arm
        folder.mkdir()
        m,o=init(arm)
        cut=d.STEPS-d.REPLAY
        trace=[]
        advance(m,o,arm,schedule,0,cut,trace)
        prev.save(folder/'resume.pt',m,o,arm,cut,sh)
        a=advance(m,o,arm,schedule,cut,d.STEPS,trace)
        prev.save(folder/'checkpoint.pt',m,o,arm,d.STEPS,sh)
        rng=torch.get_rng_state()
        z,zo=restore(folder/'resume.pt',arm,cut,sh)
        b=advance(z,zo,arm,schedule,cut,d.STEPS,trace)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict())
                and torch.equal(rng,torch.get_rng_state()),'recovery')
        require(p.digest(trace[:d.STEPS])==scope['trace_sha256'] and trace[d.STEPS:]==trace[cut:d.STEPS],'trace')
        (folder/'trace.json').write_bytes(p.canonical(trace))
        save_file(m.state_dict(),str(folder/'weights.safetensors'))
        require(equal(load_file(str(folder/'weights.safetensors')),m.state_dict()),'binary')
        require(len(o.state)==len(list(m.parameters())) and all(st['step'].item()==d.STEPS for st in o.state.values()),'optimizer count')
        panels=evaluate(m,arm,rows)
        cpu=time.process_time()-start
        require(0<cpu<=1800,'CPU')
        report=dict(arm=arm,scope=sh,parameters=sum(x.numel() for x in m.parameters()),panels=panels,
                    recovery_losses=[a,b],recovery_bit_exact=True,cpu=cpu,promotion=False)
        (folder/'benchmark.json').write_text(json.dumps(report,allow_nan=False))
        with db:
            require(db.execute("UPDATE work SET cpu=?,status='complete' WHERE arm=? AND status='reserved'",
                               (cpu,arm)).rowcount==1,'ledger')
        print('F70_RESULT',arm,cpu,{k:v['exact'] for k,v in panels.items()},flush=True)
    db.row_factory=sqlite3.Row
    ledger=[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')]
    db.close()
    (out/'ledger.json').write_text(json.dumps(ledger))


if __name__=='__main__':
    main(*sys.argv[1:])
