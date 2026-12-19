"""Read-only reconstruction of trained arms and historical promotion gates."""
import hashlib
import json
import math
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file
from model import equal, require
from neural84 import Adapter, frozen
from train87 import init, setup
from verify63_continuation import verify_manifest
from score88 import score, digits
from corpus86 import overlap, load, c
from panel89 import fresh, identities
from panel90 import build as f90
from panel91 import rows
import plan91 as d
from audit88 import failures, metrics, paired


def restore(folder,scope):
    book=json.loads((folder/'ledger.json').read_bytes())
    require(book['scope']==scope and book['primary']==600 and book['replay']==8 and
            book['positions']==608*4096 and book['recovery'] is True and
            book['promotion'] is False and 0<book['cpu']<3600,'ledger')
    losses=book['losses']
    require(len(losses)==608 and all(math.isfinite(v) and v>=0 for v in losses)
            and losses[-16:-8]==losses[-8:],'loss history')
    m=Adapter().eval()
    params=list(m.parameters())
    require(sum(w.numel() for w in params)==book['parameters'],'parameter count')
    for file,step in (('resume.pt',592),('final.pt',600)):
        ck=torch.load(folder/file,map_location='cpu',weights_only=True)
        require(ck['scope']==scope and ck['step']==step and ck['rng'].dtype==torch.uint8,'identity')
        m.load_state_dict(ck['model'],strict=True)
        state=ck['optimizer']['state']
        require(set(state)==set(range(13)),'optimizer states')
        for i,w in enumerate(params):
            require(torch.isfinite(w).all() and state[i]['step'].item()==step and
                    (state[i]['exp_avg_sq']>=0).all(),'state')
            for key in ('exp_avg','exp_avg_sq'):
                v=state[i][key]
                require(v.shape==w.shape and v.dtype==w.dtype==torch.float32 and torch.isfinite(v).all(),'moments')
    require(equal(load_file(str(folder/'weights.safetensors')),m.state_dict()),'weight parity')
    return m,book['cpu']


def counts(y,h,p,matched):
    m=metrics(y,h,p)
    m['confusion']=[[sum(a==i and b==j for a,b in zip(y,p,strict=True)) for j in range(3)] for i in range(3)]
    if matched:
        require(len(y)%3==0 and all(sorted(y[i:i+3])==[0,1,2] for i in range(0,len(y),3)),'groups')
        m['complete']=sum(p[i:i+3]==y[i:i+3] for i in range(0,len(y),3))
    return m


def compare(records):
    result={}
    for seed in d.SEEDS:
        result[seed]={}
        for mode in d.MODES:
            report={}
            for k,panel in records.items():
                y,h=[list(map(int,panel[key])) for key in ('labels','high')]
                mm=k in ('matched','fresh_validation','fresh_test','f90','f91')
                preds={m:list(map(int,r['pred'])) for m,r in panel['seeds'][seed]['scores'].items()}
                a,b=[counts(y,h,preds[m],mm) for m in ('parent',mode)]
                report[k]=dict(parent=a,calibrated=b,change=paired(y,preds['parent'],preds[mode]))
            bad=failures(report)
            for k in ('fresh_validation','fresh_test','f90','f91'):
                a,b=[report[k][m] for m in ('parent','calibrated')]
                for metric in ('hard','complete'):
                    if b[metric]<a[metric]:
                        bad.append(k+'_'+metric)
                if b['false']>a['false']:
                    bad.append(k+'_false')
                if b['missed']>=a['missed']:
                    bad.append(k+'_missed')
            if report['f91']['change']['delta']<=0:
                bad.append('f91_no_gain')
            result[seed][mode]=dict(failed_checks=bad,panels=report)
    return result


def run(root,cache,trained,out,parent,history,fresh_meta,f90_meta):
    setup('portable')
    hashes=verify_manifest(trained)
    natural,panels,manifest=d.preflight(root,cache)
    require(json.loads((trained/'manifest.json').read_bytes())==manifest,'manifest')
    _,aux,_,_=load(root,cache)
    extra=fresh(root,cache,natural,aux,panels)
    old=json.loads(history.read_bytes())['panels']
    prev=json.loads(fresh_meta.read_bytes())['panels']
    prior90=json.loads(f90_meta.read_bytes())['panels']['control']
    for k,p in extra.items():
        require(identities(p)==prev[k]['digest'],'F89 identities')
    panels.update(extra,f90=f90(),f91=rows('test'))
    source=(trained/'source.txt').read_text().strip()
    reservation=(trained/'reservation.txt').read_text().strip()
    records={}
    total=0.
    for seed in d.SEEDS:
        base=frozen(root,seed)
        heads=[init(seed,parent)[0].eval()]
        for mode in d.MODES:
            scope=dict(seed=seed,mode=mode,manifest=d.hash_rows(manifest),plan=d.hash_rows(d.plan(seed)),
                       source=source,reservation=reservation)
            head,cpu=restore(trained/(seed+'_'+mode),scope)
            total+=cpu
            heads.append(head)
        for name,rs in panels.items():
            for split in ([False,True] if name in ('action','challenge') else [False]):
                key=name+('_clauses' if split else '')
                if key not in records:
                    records[key]=dict(labels=digits([r['label'] for r in rs]),
                                      high=digits([int(overlap(r)) for r in rs]),seeds={})
                record,packed=score(base,heads,rs,split)
                record['scores']={k:v for k,v in zip(('frozen','parent','ce','contrast'),record['scores'].values(),strict=True)}
                reference=old.get(key,prev.get(key,prior90 if key=='f90' else None))
                if reference:
                    require(all(records[key][k]==reference[k] for k in ('labels','high')),'historical rows')
                    require(all(record['scores'][m]['pred']==reference['seeds'][seed]['scores'][m]['pred']
                                for m in ('parent','frozen')),'historical predictions')
                records[key]['seeds'][seed]=record
                (out/(seed+'_'+key+'.b64')).write_bytes(packed)
                print('F91_SCORE',seed,key,{k:v['correct'] for k,v in record['scores'].items()},flush=True)
    require(total<3600,'training CPU budget')
    output=dict(panels=records,comparison=compare(records),training_hashes=hashes,
                training_updates=2432,positions=d.POSITIONS,arm_cpu_seconds=total,
                audit_updates=0,promotion=False,source=source,reservation=reservation)
    (out/'results.json').write_bytes(c.canonical(output))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
