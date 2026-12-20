"""Read-only F96 independent scoring with validation-only objective lock."""
import json
import math
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file
from model import equal,require
from neural84 import Adapter,frozen
from train87 import setup
from train98 import init
from verify63_continuation import verify_manifest
from score88 import score,digits
from corpus86 import overlap,load,c
from panel89 import fresh,identities
from panel90 import build as f90
from panel91 import rows
from panel92 import build as f92
import plan98 as d
from panel94 import fresh_new
from audit88 import metrics,paired
from select98 import choose,KEYS
from gates92 import gates

def restore(folder,scope):
    book=json.loads((folder/'ledger.json').read_bytes())
    require(book['scope']==scope and book['primary']==600 and book['replay']==8 and
            book['positions']==608*7168 and book['recovery'] is True and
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


def mnli_eval(cache,natural,panels):
    from corpus68 import mnli
    blocked=set()
    for r in natural+[r for rs in panels.values() for r in rs]+rows('fit'):
        blocked.update(c.keys(r))
    groups=set()
    for r in natural:
        if c.groupkey(r):groups.add(c.groupkey(r))
    output={}
    for name,split,genres in [('mnli_validation','validation_matched',d.GENRES),
                              ('mnli_test','validation_mismatched',('verbatim','oup'))]:
        rs=d.pick(mnli(cache/f'mnli-{split}.parquet',split),None,blocked,groups,genres,40,c)
        x,g=c.quarantine(rs);blocked.update(x);groups.update(g)
        output[name]=rs
    return output


def run(root,cache,trained,out,parent,earlier,history_path,fresh_meta,held94,held95):
    setup("portable")
    hashes=verify_manifest(trained)
    natural,panels,manifest=d.preflight(root,cache,held94,held95)
    require(json.loads((trained/'manifest.json').read_bytes())==manifest,'manifest')
    _,aux,_,_=load(root,cache)
    snli=natural[:20400]
    extra=fresh(root,cache,snli,aux,panels)
    prev=json.loads(fresh_meta.read_bytes())['panels']
    for k,p in extra.items():
        require(identities(p)==prev[k]['digest']==manifest['fresh89'][k],'F89 identity')
    f94=fresh_new(root,cache,snli,aux,panels,extra)
    require(c.canonical([c.row_manifest(r) for r in f94])==held94.read_bytes(),'F94 identity replay')
    f95=fresh_new(root,cache,snli,aux,panels,dict(extra,f94=f94))
    require(c.canonical([c.row_manifest(r) for r in f95])==held95.read_bytes(),'F95 identity replay')
    f96=fresh_new(root,cache,natural,aux,panels,dict(extra,f94=f94,f95=f95))
    (out/'f96-identities.json').write_bytes(c.canonical([c.row_manifest(r) for r in f96]))
    panels.update(extra,f90=f90(),f91=rows('test'),f92=f92(),f94=f94,f95=f95,f96=f96)
    external=mnli_eval(cache,natural,panels)
    (out/'mnli-identities.json').write_bytes(c.canonical({k:[dict(c.row_manifest(r),genre=r['genre']) for r in rs] for k,rs in external.items()}))
    panels.update(external)
    # Recreate newly frozen panel from the same prior fitting and evaluation scope.
    _,original,_=d.prior.preflight(root,cache,held94,held95)
    parts,ids=d.isolate(root,cache,natural,original,held94,held95)
    require(d.hash_rows(ids)==manifest['fresh_holdout_sha256'],'fresh identity lock')
    (out/'f98-identities.json').write_bytes(c.canonical(ids))
    panels.update(parts)
    history=json.loads(history_path.read_bytes())['panels']
    source=(trained/'source.txt').read_text().strip()
    reservation=(trained/'reservation.txt').read_text().strip()
    records={}
    total=0.
    models={}
    for seed in d.SEEDS:
        base=frozen(root,seed)
        heads=[init(seed,parent)[0].eval()]
        for mode in d.MODES:
            scope=dict(seed=seed,mode=mode,manifest=d.hash_rows(manifest),
                       plan=d.hash_rows(d.plan(seed,natural)),source=source,reservation=reservation)
            head,cpu=restore(trained/(seed+'_'+mode),scope)
            total+=cpu
            heads.append(head)
        models[seed]=(base,heads)
    def evaluate(names):
        for seed,(base,heads) in models.items():
            for name in names:
                rs=panels[name]
                for split in ([False,True] if name in ('action','challenge') else [False]):
                    key=name+('_clauses' if split else '')
                    if key not in records:
                        records[key]=dict(labels=digits([r['label'] for r in rs]),
                                          high=digits([int(overlap(r)) for r in rs]),seeds={})
                    record,packed=score(base,heads,rs,split)
                    record['scores']={k:v for k,v in zip(('frozen','parent','control','neutral'),record['scores'].values(),strict=True)}
                    if key in history:
                        reference=history[key]
                        require(all(records[key][k]==reference[k] for k in ('labels','high')),'historical rows')
                        for m in ('frozen','parent'):
                            require(record['scores'][m]['pred']==reference['seeds'][seed]['scores'][m]['pred'],'F97 retained parent prediction identity')
                    records[key]['seeds'][seed]=record
                    (out/(seed+'_'+key+'.b64')).write_bytes(packed)
                    print('F98_SCORE',seed,key,{k:v['correct'] for k,v in record['scores'].items()},flush=True)
    evaluate(KEYS)
    selection=choose(records)
    (out/'selection.json').write_bytes(c.canonical(selection))
    print('F98_SELECTION_LOCK',selection,flush=True)
    evaluate([k for k in panels if k not in KEYS])
    require(total<3600,'training CPU budget')
    output=dict(panels=records,training_hashes=hashes,training_updates=2432,positions=d.POSITIONS,
                arm_cpu_seconds=total,audit_updates=0,promotion=False,source=source,reservation=reservation)
    (out/'results.json').write_bytes(c.canonical(output))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
