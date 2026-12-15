"""F69 paired inference encoders. No route head, dialogue or generation."""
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
import pairs69 as p
import language68 as old
from model import equal,require
from ledger54 import filehash

AUDIT='fc2985fb75cc3b2c738b8f79216357fc00162fa08cc5f2563bc30bdd5c9d44d6'
PANEL={'snli/validation':600,'snli/test':600,'paws/validation':400,'paws/test':400,
       'mnli/validation_matched':450,'mnli/validation_mismatched':450,'hans/test':600}


def inputs(args):
    *prior,audit,closure=args
    require(filehash(audit)==AUDIT,'audit digest')
    a=json.loads(pathlib.Path(audit).read_bytes())
    c=json.loads(pathlib.Path(closure).read_bytes())
    require(a['verified_hashes']==14 and a['positions']==46540800 and a['promotion']=='blocked'
            and c['audit']['sha256']==AUDIT and c['audit']['status']=='passed'
            and c['budget']['available_positions']==0 and not c['budget']['additional_training_authorized'],
            'F68 closure')
    rows,_,_=old.authenticate(*prior)
    require({k:len(z) for k,z in rows.items() if not k.endswith('/train')}==PANEL,'panel scope')
    schedule=p.plan(rows)
    return rows,schedule,dict(schema='F69-v1',audit68=AUDIT,manifest68=old.F68_CORPUS,
        manifest67=old.data.F67_SHA,work=p.budget(),schedule=p.digest(list(map(p.trace,schedule))),
        training_admission=0,final_evaluation_admission=0,promotion=False,route_updates=0,
        attribution={**old.data.c.PROVENANCE,**old.data.PROVENANCE})


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.words=nn.Embedding(p.VOCAB+1,24,padding_idx=0)
        self.local=nn.Conv1d(24+p.DIM,48,3,padding=1)
        self.compare=nn.Linear(48+p.DIM,32)
        self.shared=nn.Sequential(nn.Linear(256,64),nn.GELU(),nn.Dropout(.2))
        self.nli=nn.Linear(64,3)
        self.paws=nn.Linear(64,2)

    def forward(self,ids,flags):
        mask=ids.ne(0).unsqueeze(-1)
        x=torch.cat((self.words(ids),flags),-1)
        h=F.gelu(self.local(x.transpose(1,2)).transpose(1,2))
        h=F.gelu(self.compare(torch.cat((h,flags),-1)))
        s=torch.cat(((h*mask).sum(1)/mask.sum(1),h.masked_fill(~mask,-1e4).amax(1)),1)
        a,b=s[::2],s[1::2]
        z=self.shared(torch.cat((a,b,(a-b).abs(),a*b),1))
        return self.nli(z),self.paws(z)


def init(arm):
    require(arm in p.ARMS,'arm')
    torch.manual_seed(69010)
    m=PairNet()
    return m,torch.optim.AdamW(m.parameters(),lr=.001,foreach=False)


def batch(rows,context):
    pairs=[side for z in rows for side in p.encode(z,context)]
    width=max(len(ids) for ids,_ in pairs)
    require(width<=128,'token bounds')
    ids=torch.tensor([x+[0]*(width-len(x)) for x,_ in pairs])
    flags=torch.tensor([x+[[0.]*p.DIM]*(width-len(x)) for _,x in pairs],dtype=torch.float32)
    return ids,flags


def objective(nli,paws,y,margin,hard):
    n,s=nli[:6],paws[6:]
    loss=F.cross_entropy(n,y[:6])+F.cross_entropy(s,y[6:])
    if margin:
        # Gold contradiction must outrank both neutral and entailment.
        # Neutral is separately supervised, never recoded as contradiction.
        gold=n.gather(1,y[:6,None]).flatten()
        rival=n.masked_fill(F.one_hot(y[:6],3).bool(),-1e4).amax(1)
        weights=(1+hard[:6])*(1+y[:6].eq(2).float())
        loss=loss+.25*(weights*F.relu(.7+rival-gold)).mean()
        loss=loss+.15*F.relu(.7+s[0,1]-s[0,0]+s[1,0]-s[1,1])
    return loss


def advance(m,o,arm,schedule,start,end,trace):
    m.train()
    losses=[]
    for step in range(start,end):
        rows=schedule[step]
        trace.append(p.trace(rows))
        y=torch.tensor([z['label'] for z in rows])
        hard=torch.tensor([float(p.overlap(z)>=.8) for z in rows])
        o.zero_grad(set_to_none=True)
        logits=m(*batch(rows,arm.startswith('context')))
        loss=objective(*logits,y,arm.endswith('margin'),hard)
        require(bool(torch.isfinite(loss)),'loss')
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        o.step()
        losses.append(float(loss.detach()))
    return losses


def save(path,m,o,arm,step,scope):
    torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),arm=arm,step=step,
                    scope=scope,rng=torch.get_rng_state()),path)


def restore(path,arm,step,scope):
    d=torch.load(path,weights_only=True,map_location='cpu')
    require((d['arm'],d['step'],d['scope'])==(arm,step,scope),'checkpoint scope')
    m,o=init(arm)
    m.load_state_dict(d['model'])
    o.load_state_dict(d['optimizer'])
    torch.set_rng_state(d['rng'])
    return m,o


@torch.inference_mode()
def evaluate(m,arm,rows):
    m.eval()
    context=arm.startswith('context')
    panels={}
    for key,size in PANEL.items():
        data=rows[key]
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
            logits=m(*batch(group,context))[task]
            if not start:
                single=torch.cat([m(*batch([z],context))[task] for z in group])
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
                name='/'.join([row.get('genre') or row['source'],old.overlap(row),str(y)])
                g=groups.setdefault(name,[0,0])
                g[0]+=1
                g[1]+=int(k==y)
        require(math.isfinite(nll) and delta<=2e-5 and agree==32,'FP32 parity')
        panels[key]=dict(count=size,exact=sum(matrix[j][j] for j in range(n)),confusion=matrix,
                         groups=groups,nll=nll/size,predictions=predictions,max_delta=delta,agreement=agree)
    return panels


def reserve(db,arm):
    with db:
        db.execute('BEGIN IMMEDIATE')
        entries=db.execute('SELECT arm,status,cpu FROM work').fetchall()
        require(len(entries)<len(p.ARMS) and arm==p.ARMS[len(entries)] and
                all(status=='complete' for _,status,_ in entries),'reservation conflict')
        p.budget()
        require(sum(z[2] for z in entries)+1800<=43200,'CPU')
        db.execute('INSERT INTO work VALUES(?,?,?,?,?,?)',
                   (arm,p.STEPS,p.REPLAY,(p.STEPS+p.REPLAY)*p.POSITIONS,1800,'reserved'))


def main(*args):
    *source,out=args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    resource.setrlimit(resource.RLIMIT_CPU,(7200,7200))
    rows,schedule,scope=inputs(source)
    out=pathlib.Path(out)
    out.mkdir()
    (out/'scope.json').write_text(json.dumps(scope,indent=2))
    sh=p.digest(scope)
    db=old.l.ledger_open(out/'ledger.sqlite')
    for arm in p.ARMS:
        reserve(db,arm)
        start=time.process_time()
        d=out/arm
        d.mkdir()
        m,o=init(arm)
        cut=p.STEPS-p.REPLAY
        trace=[]
        advance(m,o,arm,schedule,0,cut,trace)
        save(d/'resume.pt',m,o,arm,cut,sh)
        a=advance(m,o,arm,schedule,cut,p.STEPS,trace)
        save(d/'checkpoint.pt',m,o,arm,p.STEPS,sh)
        rng=torch.get_rng_state()
        z,zo=restore(d/'resume.pt',arm,cut,sh)
        b=advance(z,zo,arm,schedule,cut,p.STEPS,trace)
        require(a==b and equal(m.state_dict(),z.state_dict()) and equal(o.state_dict(),zo.state_dict())
                and torch.equal(rng,torch.get_rng_state()),'recovery')
        require(p.digest(trace[:p.STEPS])==scope['schedule'] and trace[p.STEPS:]==trace[cut:p.STEPS],'trace')
        (d/'trace.json').write_bytes(p.canonical(trace))
        save_file(m.state_dict(),str(d/'weights.safetensors'))
        require(equal(load_file(str(d/'weights.safetensors')),m.state_dict()),'binary')
        panels=evaluate(m,arm,rows)
        cpu=time.process_time()-start
        require(0<cpu<=1800,'CPU')
        report=dict(arm=arm,scope=sh,parameters=sum(x.numel() for x in m.parameters()),panels=panels,
                    recovery_losses=[a,b],recovery_bit_exact=True,cpu=cpu,promotion=False)
        (d/'benchmark.json').write_text(json.dumps(report,allow_nan=False))
        with db:
            require(db.execute("UPDATE work SET cpu=?,status='complete' WHERE arm=? AND status='reserved'",
                               (cpu,arm)).rowcount==1,'ledger')
        print('F69_RESULT',arm,cpu,{k:v['exact'] for k,v in panels.items()},flush=True)
    db.row_factory=sqlite3.Row
    ledger=[dict(z) for z in db.execute('SELECT * FROM work ORDER BY arm')]
    db.close()
    (out/'ledger.json').write_text(json.dumps(ledger))


if __name__=='__main__':
    main(*sys.argv[1:])
