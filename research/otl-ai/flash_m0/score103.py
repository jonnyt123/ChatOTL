"""F103 independent sidecar restoration, parent replay and validation-only selection."""
import base64
import json
import math
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file
from model import equal,require
from neural84 import Adapter,frozen,encode
from train87 import setup
from train103 import Residual,Composite,parent_model
from verify63_continuation import verify_manifest
from score88 import digits
from corpus86 import overlap,load,c
from panel89 import fresh,identities
from panel90 import build as f90
from panel91 import rows
from panel92 import build as f92
import plan103 as d
from panel94 import fresh_new
from audit88 import metrics,paired
from select103 import choose,KEYS
from gates92 import gates

def entailment_flips(parent,candidate):
    return int(((parent.argmax(-1)==0)!=(candidate.argmax(-1)==0)).sum().item())

def pool(values,n):
    return (values-values[:,:,1:2]).reshape(4,n,2,3).amax(2)

@torch.no_grad()
def score(backbone,models,rows,split):
    """Identical historical pooling, with direct and pooled guard checks separated."""
    def infer(batch):
        x=encode(backbone,batch)
        return torch.stack([x[0]]+[m(*x) for m in models])
    expanded=[dict(a=part+'.',b=r['b']) for r in rows for part in r['a'][:-1].split('. ')] if split else rows
    require(len(expanded)==len(rows)*(2 if split else 1),'clause inventory')
    values=torch.cat([infer(expanded[i:i+48]) for i in range(0,len(expanded),48)],dim=1)
    singles=torch.cat([infer([r]) for r in expanded[:24]],dim=1)
    delta=(singles-values[:,:24]).abs().max().item()
    require(torch.isfinite(values).all() and delta<=2e-5 and torch.equal(singles.argmax(-1),values[:,:24].argmax(-1)),'padding parity')
    direct={m:entailment_flips(values[1],values[i]) for i,m in enumerate(('control','neutral'),2)}
    require(not any(direct.values()),'direct entailment invariant')
    prepool=base64.b64encode(values.contiguous().numpy().astype('<f4',copy=False).tobytes()) if split else None
    if split:values=pool(values,len(rows))
    combined={m:entailment_flips(values[1],values[i]) for i,m in enumerate(('control','neutral'),2)}
    y=torch.tensor([r['label'] for r in rows])
    out={}
    for name,z in zip(('frozen','parent','control','neutral'),values,strict=True):
        pred=z.argmax(1)
        out[name]=dict(pred=digits(pred.tolist()),correct=int((pred==y).sum()),
            nll=-z.double().log_softmax(1)[torch.arange(len(rows)),y].mean().item())
    return dict(scores=out,max_delta=delta,guard=dict(direct=direct,combined=combined)),base64.b64encode(values.contiguous().numpy().astype('<f4',copy=False).tobytes()),prepool

def restore(folder,scope):
    book=json.loads((folder/'ledger.json').read_bytes())
    require(book['effective_lr']==d.LR and book['scope']==scope and book['primary']==600 and book['replay']==8 and
            book['positions']==608*7168 and book['recovery'] is True and
            book['promotion'] is False and 0<book['cpu']<3600,'ledger')
    losses=book['losses']
    require(len(losses)==608 and all(math.isfinite(v) and v>=0 for v in losses)
            and losses[-16:-8]==losses[-8:],'loss history')
    m=Residual(scope['mode']).eval()
    params=list(m.parameters())
    require(sum(w.numel() for w in params)==book['parameters'],'parameter count')
    for file,step in (('resume.pt',592),('final.pt',600)):
        ck=torch.load(folder/file,map_location='cpu',weights_only=True)
        require(ck['scope']==scope and ck['step']==step and ck['rng'].dtype==torch.uint8,'identity')
        m.load_state_dict(ck['model'],strict=True)
        require(ck['optimizer']['param_groups'][0]['lr']==d.LR,'effective rate')
        state=ck['optimizer']['state']
        require(set(state)==set(range(len(params))),'optimizer states')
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


def run(root,cache,trained,out,parent,earlier,history_path,history102_path,fresh_meta,held94,held95,held101,held102):
    setup("portable")
    hashes=verify_manifest(trained)
    natural,panels,manifest,ids=d.prepare(root,cache,held94,held95,held101,held102)
    require(json.loads((trained/'manifest.json').read_bytes())==manifest,'manifest')
    for filename,inventory in ids.items():
        (out/filename).write_bytes(c.canonical(inventory))
    require(c.filehash(history_path)==d.F101_RESULTS,'F101 history digest')
    history=json.loads(history_path.read_bytes())['panels']
    require(c.filehash(history102_path)==d.F102_RESULTS,'F102 history digest')
    history102=json.loads(history102_path.read_bytes())['panels']
    source=(trained/'source.txt').read_text().strip()
    reservation=(trained/'reservation.txt').read_text().strip()
    records={}
    total=0.
    models={}
    for seed in d.SEEDS:
        base=frozen(root,seed)
        role=parent_model(seed,parent)
        heads=[role]
        for mode in d.MODES:
            scope=dict(seed=seed,mode=mode,manifest=d.hash_rows(manifest),
                       plan=d.hash_rows(d.plan(seed,natural)),source=source,reservation=reservation)
            head,cpu=restore(trained/(seed+'_'+mode),scope)
            total+=cpu
            heads.append(Composite(role,head).eval())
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
                    record,packed,prepool=score(base,heads,rs,split)
                    if prepool is not None:(out/(seed+'_'+key+'_direct.b64')).write_bytes(prepool)
                    record['scores']={k:v for k,v in zip(('frozen','parent','control','neutral'),record['scores'].values(),strict=True)}
                    if key in history:
                        reference=history[key]
                        require(all(records[key][k]==reference[k] for k in ('labels','high')),'historical rows')
                        for m in ('frozen','parent'):
                            require(record['scores'][m]['pred']==reference['seeds'][seed]['scores'][m]['pred'],'F100 retained parent prediction identity')
                    if key in history102:
                        reference102=history102[key]
                        require(records[key]['labels']==reference102['labels'] and records[key]['high']==reference102['high'],'F102 retained rows')
                        for m in ('frozen','parent'):
                            require(record['scores'][m]['pred']==reference102['seeds'][seed]['scores'][m]['pred'],'F102 retained parent prediction identity')
                    records[key]['seeds'][seed]=record
                    (out/(seed+'_'+key+'.b64')).write_bytes(packed)
                    print('F103_SCORE',seed,key,{k:v['correct'] for k,v in record['scores'].items()},flush=True)
    evaluate(KEYS)
    selection=choose(records)
    (out/'selection.json').write_bytes(c.canonical(selection))
    print('F103_SELECTION_LOCK',selection,flush=True)
    evaluate([k for k in panels if k not in KEYS])
    require(total<3600,'training CPU budget')
    output=dict(panels=records,training_hashes=hashes,training_updates=2432,positions=d.POSITIONS,
                arm_cpu_seconds=total,audit_updates=0,promotion=False,source=source,reservation=reservation)
    (out/'results.json').write_bytes(c.canonical(output))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

