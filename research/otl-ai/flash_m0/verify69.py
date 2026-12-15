"""Reacquire sources and audit F69 snapshots on a clean runner. No optimizer updates."""
import collections
import json
import math
import pathlib
import sqlite3
import sys

import torch
from safetensors.torch import load_file

import language69 as l
import pairs69 as p
from model import equal,require
from verify63_continuation import verify_manifest


def read(path):
    return json.loads(path.read_bytes())


def exposures(trace,schedule):
    require(len(trace)==3000 and trace[2980:]==trace[2960:2980],'replay trace')
    seen=collections.defaultdict(set)
    counts=collections.Counter()
    hard=collections.Counter()
    replay=collections.Counter()
    for i,batch in enumerate(trace):
        step=i if i<2980 else i-20
        require(len(batch)==8,'batch size')
        for (s,index,y),z in zip(batch,schedule[step],strict=True):
            require((s,index,y)==(z['source'],z['index'],z['label']) and z['split']=='train','exposure identity')
            require(s in ('snli','mnli','paws'),'source')
            if i>=2980:
                replay[s]+=1
                continue
            seen[s].add(index)
            counts[s]+=1
            if p.overlap(z)>=.8:
                hard[s+'/'+str(y)]+=1
    unique={s:len(v) for s,v in seen.items()}
    require(counts==dict(snli=8940,mnli=8940,paws=5960) and unique==dict(snli=8940,mnli=5400,paws=5960)
            and replay==dict(snli=60,mnli=60,paws=40),'coverage')
    return dict(primary=counts,unique=unique,replay=replay,high_overlap=hard,trace_sha256=p.digest(trace))


def state(d,arm,sh,final):
    step=2980 if final else 2960
    m,o=l.restore(d/('checkpoint.pt' if final else 'resume.pt'),arm,step,sh)
    require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in m.state_dict().values()),'FP32')
    require(len(o.state)==len(list(m.parameters())),'optimizer coverage')
    for w in m.parameters():
        st=o.state[w]
        require(st['step'].item()==step and all(
            st[k].shape==w.shape and st[k].dtype==torch.float32 and torch.isfinite(st[k]).all()
            for k in ('exp_avg','exp_avg_sq')),'Adam moments')
    if final:
        require(equal(m.state_dict(),load_file(str(d/'weights.safetensors'))),'weights')
    return m.eval(),len(o.state)


def reconcile(key,rs,panel):
    n=2 if key.startswith(('hans/','paws/')) else 3
    matrix=[[0]*n for _ in range(n)]
    groups={}
    require(len({z['index'] for z in rs})==len(rs)==panel['count']==len(panel['predictions']),'row count')
    for z,(idx,y,k) in zip(rs,panel['predictions'],strict=True):
        require((z['index'],z['label'])==(idx,y) and type(k) is int and 0<=k<n,'official identity')
        matrix[y][k]+=1
        bucket='/'.join([z.get('genre') or z['source'],l.old.overlap(z),str(y)])
        g=groups.setdefault(bucket,[0,0])
        g[0]+=1
        g[1]+=int(y==k)
    require(matrix==panel['confusion'] and sum(row[i] for i,row in enumerate(matrix))==panel['exact']
            and groups==panel['groups'],'matrix or subgroup')


def diagnostics(rs,predictions):
    # Independent of prediction and gold label. Crossings include harmless
    # reordering, so they are a word-order probe, not verified role labels.
    counts={}
    for z,(_,y,k) in zip(rs,predictions,strict=True):
        a,b=(p.words(z[key]) for key in ('a','b'))
        idx=[b.index(w) for w in a if w not in p.STOP and a.count(w)==b.count(w)==1]
        slices=['crossing' if idx!=sorted(idx) else 'no_crossing']
        if any(map(p.negative,a))!=any(map(p.negative,b)):
            slices.append('negation_asymmetry')
        if p.overlap(z)>=.8:
            slices.append('high_overlap')
        # A tight surface form isolates same-verb argument swaps only.
        if len(a)==len(b)==5 and a[0]==a[3]==b[0]==b[3]=='the' and a[1]!=a[4] and b[1:]==[a[4],a[2],'the',a[1]]:
            slices.append('swapped_definite_arguments')
        for name in slices:
            c=counts.setdefault(name+'/'+str(y),[0,0])
            c[0]+=1
            c[1]+=int(y==k)
    return counts


@torch.inference_mode()
def verify_panels(m,arm,rows,panels):
    require(set(panels)==set(l.PANEL),'panels')
    results={}
    for key,report in panels.items():
        rs=rows[key]
        reconcile(key,rs,report)
        context=arm.startswith('context')
        task=int(key.startswith('paws'))
        # Rebatch the full panel independently of training's 32-pair evaluator.
        logits=torch.cat([m(*l.batch(rs[i:i+17],context))[task] for i in range(0,len(rs),17)])
        single=torch.cat([m(*l.batch([z],context))[task] for z in rs[:32]])
        delta=float((logits[:32]-single).abs().max())
        require(delta<=2e-5 and 0<=report['max_delta']<=2e-5 and report['agreement']==32
                and torch.equal(logits[:32].argmax(1),single.argmax(1)),'FP32 parity')
        y=torch.tensor([z['label'] for z in rs])
        preds=logits.argmax(1)
        probs=logits.double().softmax(1)
        if key=='hans/test':
            preds=preds.ne(0).long()
            probs=torch.stack((probs[:,0],probs[:,1]+probs[:,2]),1)
        nll=float(-probs[torch.arange(len(y)),y].log().mean())
        require(abs(report['nll']-nll)<=2e-5 and preds.tolist()==[x[2] for x in report['predictions']],'NLL or outputs')
        results[key]={**{k:v for k,v in report.items() if k!='predictions'},'diagnostics':diagnostics(rs,report['predictions']),'audit_delta':delta,'audit_nll':nll}
    return results


def contrasts(preds):
    out={}
    for a,b in [('lexical_ce','context_ce'),('lexical_margin','context_margin'),
                ('lexical_ce','lexical_margin'),('context_ce','context_margin')]:
        pairs={}
        for key in l.PANEL:
            wins=losses=0
            for (i,y,k),(j,u,v) in zip(preds[a][key],preds[b][key],strict=True):
                require((i,y)==(j,u),'pair identity')
                wins+=int(k!=y and v==y)
                losses+=int(k==y and v!=y)
            pairs[key]=dict(gains=wins,losses=losses,net=wins-losses)
        out[a+' to '+b]=pairs
    return out


def main(*args):
    *source,root,out=args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=pathlib.Path(root)
    hashes=verify_manifest(root)
    require(len(hashes)==24,'snapshot size')
    rows,schedule,scope=l.inputs(source)
    require(read(root/'scope.json')==scope,'scope')
    sh=p.digest(scope)
    ledger=read(root/'ledger.json')
    with sqlite3.connect('file:'+str(root/'ledger.sqlite')+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','integrity')
        require(ledger==[dict(r) for r in db.execute('SELECT * FROM work ORDER BY arm')],'ledger')
    require([r['arm'] for r in ledger]==sorted(p.ARMS),'identities')
    summaries={}
    preds={}
    exposure=None
    for r in ledger:
        arm=r['arm']
        d=root/arm
        b=read(d/'benchmark.json')
        require((r['primary_updates'],r['replay_updates'],r['positions'],r['status'])==
                (2980,20,12288000,'complete') and 0<r['cpu']==b['cpu']<=1800,'work')
        require(arm==b['arm'] and b['scope']==sh and b['promotion'] is False,'report')
        trace=exposures(read(d/'trace.json'),schedule)
        require(exposure is None or exposure==trace,'matched traces')
        exposure=trace
        a,c=b['recovery_losses']
        require(b['recovery_bit_exact'] is True and len(a)==20 and a==c and all(map(math.isfinite,a)),'recovery')
        state(d,arm,sh,False)
        m,n=state(d,arm,sh,True)
        require(sum(w.numel() for w in m.parameters())==b['parameters'],'parameters')
        panels=verify_panels(m,arm,rows,b['panels'])
        summaries[arm]=dict(panels=panels,parameters=b['parameters'],tensors=len(m.state_dict()),optimizer_states=n)
        preds[arm]={k:v['predictions'] for k,v in b['panels'].items()}
    require(sum(r['positions'] for r in ledger)==49152000 and len({z['parameters'] for z in summaries.values()})==1,'budget')
    result=dict(hashes=hashes,scope=scope,ledger=ledger,exposure_per_arm=exposure,reports=summaries,
                paired=contrasts(preds),optimizer_updates=0,promotion=False)
    pathlib.Path(out).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print('F69_AUDIT_PASS',len(hashes),sum(r['cpu'] for r in ledger))


if __name__=='__main__':
    main(*sys.argv[1:])
