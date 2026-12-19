"""Independent read-only scoring. Reconstruct data and verify both checkpoint states."""
import base64
import json
from pathlib import Path
import sys
import torch
from model import require
import train87 as t
import plan87 as d
from corpus86 import overlap
from neural84 import encode,frozen
from verify63_continuation import verify_manifest
from score84 import restore,digits
from compare87 import MODES


@torch.no_grad()
def score(backbone,models,rows,split):
    # Natural pairs always use the complete original text. For the synthetic
    # benchmark only, also score separate clauses under identical pooling.
    def infer(batch):
        x = encode(backbone,batch)
        return torch.stack([x[0]]+[m(*x) for m in models])
    if split:
        expanded = [dict(a=part+'.',b=r['b']) for r in rows for part in r['a'][:-1].split('. ')]
        require(len(expanded)==len(rows)*2,'binary clauses')
    else:
        expanded = rows
    values = torch.cat([infer(expanded[i:i+48]) for i in range(0,len(expanded),48)],dim=1)
    singles = torch.cat([infer([r]) for r in expanded[:24]],dim=1)
    delta = (singles-values[:,:24]).abs().max().item()
    require(torch.isfinite(values).all() and delta<=2e-5 and
            torch.equal(singles.argmax(-1),values[:,:24].argmax(-1)),'padding parity')
    if split:
        margins = values-values[:,:,1:2]
        values = margins.reshape(len(MODES),len(rows),2,3).amax(2)
    # Save full precision decision scores, including the pooled clause scores.
    raw = values.contiguous().numpy().astype('<f4',copy=False).tobytes()
    y = torch.tensor([r['label'] for r in rows])
    out = {}
    for name,z in zip(MODES,values,strict=True):
        pred = z.argmax(1)
        nll = -z.double().log_softmax(1)[torch.arange(len(rows)),y].mean().item()
        out[name] = dict(pred=digits(pred.tolist()),correct=int((pred==y).sum()),nll=nll)
    return dict(scores=out,max_delta=delta),base64.b64encode(raw)


def run(root,cache,trained,out,parent,history):
    t.setup('portable')
    files = verify_manifest(trained)
    train,aux,panels,manifest = d.load(root,cache)
    require(d.c.canonical(manifest)==(trained/'manifest.json').read_bytes()
            and files['manifest.json']==t.MANIFEST,'manifest')
    source = (trained/'source.txt').read_text().strip()
    reservation = (trained/'reservation.txt').read_text().strip()
    require(d.c.filehash(history)=='92bbc884faa59ba5071c0bb6e006b938923cd3bb884ab7e12d586713d81a442f','audit pin')
    old = json.loads(history.read_bytes())
    require(old['training_hashes']==files and old['source']==source and old['reservation']==reservation,'identity')
    records = {}
    total = 0.
    for seed in t.SEEDS:
        backbone = frozen(root,seed)
        models = [t.init(seed,parent)[0].eval()]
        for mode in t.MODES:
            plan = d.schedule(seed)
            scope = dict(seed=seed,mode=mode,manifest=t.MANIFEST,plan=d.c.digest(d.c.canonical(plan)),
                         source=source,reservation=reservation)
            head,cpu = restore(trained/(seed+'_'+mode),scope)
            total += cpu
            models.append(head)
        for name,rows in panels.items():
            for split in ([False,True] if name in ('action','challenge') else [False]):
                key = name+('_clauses' if split else '')
                if key not in records:
                    records[key] = dict(labels=digits([r['label'] for r in rows]),
                                        high=digits([int(overlap(r)) for r in rows]),seeds={})
                result,packed = score(backbone,models,rows,split)
                prior = old['panels'][key]
                require(all(prior[k]==records[key][k] for k in ('labels','high')),'panel')
                for m in MODES:
                    require(result['scores'][m]['pred']==prior['seeds'][seed]['scores'][m]['pred'],'historical predictions')
                (out/(seed+'_'+key+'.b64')).write_bytes(packed)
                records[key]['seeds'][seed] = result
                print('F88_SCORE',seed,key,len(rows),{k:v['correct'] for k,v in result['scores'].items()},flush=True)
    require(total<3600,'CPU budget')
    require(set(records)==set(old['panels']),'coverage')
    (out/'metadata.json').write_bytes(d.c.canonical(dict(modes=MODES,training_hashes=files,
        audit_sha256=d.c.filehash(history),optimizer_updates=0,promotion=False,
        predictions_verified=sum(len(v['labels'])*2*len(MODES) for v in records.values()))))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
