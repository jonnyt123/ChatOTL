"""Independent read-only scoring. Reconstruct data and verify both checkpoint states."""
import json
from pathlib import Path
import sys
from model import require
import train87 as t
import plan87 as d
from corpus86 import overlap
from neural84 import frozen
from verify63_continuation import verify_manifest
from score84 import restore,digits
from compare87 import MODES


from score88 import score
from panel89 import fresh,identities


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
    panels = fresh(root,cache,train,aux,panels)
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
        for key,rows in panels.items():
            if key not in records:
                records[key] = dict(labels=digits([r['label'] for r in rows]),
                                    high=digits([int(overlap(r)) for r in rows]),
                                    digest=identities(rows),seeds={})
                (out/(key+'.json')).write_bytes(d.c.canonical([d.c.row_manifest(r) for r in rows]))
            result,packed = score(backbone,models,rows,False)
            (out/(seed+'_'+key+'.b64')).write_bytes(packed)
            records[key]['seeds'][seed] = result
    require(total<3600,'historical CPU budget')
    (out/'metadata.json').write_bytes(d.c.canonical(dict(modes=MODES,training_hashes=files,
        audit_sha256=d.c.filehash(history),optimizer_updates=0,promotion=False,panels=records)))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
