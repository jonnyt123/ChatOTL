"""Score the precommitted synthetic F90 controls without training or policy tuning."""
from score88 import (t, d, frozen, restore, score, verify_manifest, require, overlap, digits, MODES)
import json
import sys
from pathlib import Path
from panel90 import build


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
    rows = build()
    known = {r[k].lower() for group in [train,aux,*panels.values()] for r in group for k in ('a','b')}
    require(not any(r[k].lower() in known for r in rows for k in ('a','b')), 'sentence reuse')
    require(len(rows)==len({(r['a'],r['b']) for r in rows})==3072, 'coverage')
    metadata = dict(labels=digits([r['label'] for r in rows]),
                    high=digits([int(overlap(r)) for r in rows]),seeds={},
                    digest=d.c.digest(d.c.canonical(rows)))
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
        result,packed = score(backbone,models,rows,False)
        (out/(seed+'_control.b64')).write_bytes(packed)
        metadata['seeds'][seed] = result
    require(total<3600,'historical CPU budget')
    (out/'metadata.json').write_bytes(d.c.canonical(dict(panels=dict(control=metadata),
        modes=MODES,training_hashes=files,optimizer_updates=0,promotion=False)))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
