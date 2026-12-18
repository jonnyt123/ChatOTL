"""Pinned SNLI 1.0 train identities, official evaluation splits and F83 controls."""
import json
import re
from pathlib import Path
from collections import Counter
import corpus67 as c
from corpus67 import require
import panel83
import challenge83

TRACE = '45b42d947fc4fa06c446188f5b63b8c995669a41a9c504292c35eb9ee958e2f8'
TOKEN = re.compile(r"\w+(?:['’]\w+)?")
SYNTHETIC = '581d6ba8df1c1c9ba74d77f84454a40842428a3473e42dee9115e42f4c5fe22e'


def eligible(row):
    return (row['label'] in (0,1,2) and c.eligible(row)
            and all(0<len(TOKEN.findall(row[k].lower()))<=64 for k in ('a','b')))


def overlap(row):
    left,right = [set(TOKEN.findall(row[k].lower())) for k in ('a','b')]
    return 5*len(left&right)>=4*len(right)


def identities(rows):
    return c.digest(c.canonical([c.row_manifest(r) for r in rows]))


def evaluation(rows,blocked,groups):
    seen = set()
    out = []
    for r in rows:
        require(r['source']=='snli' and r['split'] in ('validation','test'),'evaluation split')
        if not eligible(r) or c.keys(r)&blocked or c.groupkey(r) in groups:
            continue
        key = c.pairkey(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def load(root,cache):
    cache = Path(cache)
    archive = cache/'snli.zip'
    trace = Path(root)/'context_control_a/trace.json'
    require(c.filehash(trace)==TRACE,'frozen training trace')
    history = json.loads(trace.read_bytes())
    require(len(history)==6000 and history[5960:5980]==history[5980:],'history replay')
    labels = {}
    for batch in history[:5980]:
        for source,index,label in batch:
            if source=='snli':
                require(labels.setdefault(index,label)==label,'conflicting source ID')
    require(len(labels)==17484,'SNLI trace coverage')
    if not archive.exists():
        try:
            c.fetch(c.SNLI_URL,c.SNLI_SHA,archive,100_000_000,c.SNLI_SIZE)
        except OSError:
            c.fetch(c.SNLI_ORIGINAL,c.SNLI_SHA,archive,100_000_000,c.SNLI_SIZE)
    require(archive.stat().st_size==c.SNLI_SIZE and c.filehash(archive)==c.SNLI_SHA,'SNLI archive')
    approved = [r for r in c.snli_rows(archive,'train') if r['index'] in labels]
    require(len(approved)==len(labels) and all(labels[r['index']]==r['label'] for r in approved),
            'source labels')
    official = {k:list(c.snli_rows(archive,k)) for k in ('validation','test')}
    held,images = c.quarantine(official['validation']+official['test'])
    train = [r for r in approved if eligible(r) and not c.keys(r)&held and c.groupkey(r) not in images]
    require(len(train)>=12000,'natural training coverage')
    synthetic = panel83.fit()
    require(c.digest(c.canonical(synthetic))==SYNTHETIC,'synthetic identity')
    banned,groups = c.quarantine(approved)
    for r in synthetic:
        banned.update(c.keys(r))
    panels = {}
    for k,rows in official.items():
        panels[k] = evaluation(rows,banned,groups)
        require(len(panels[k])>=6000 and sum(map(overlap,panels[k]))>=400,'evaluation coverage')
        sentences,ids = c.quarantine(rows)
        banned.update(sentences)
        groups.update(ids)
    panels.update(action=panel83.fresh(),challenge=challenge83.build())
    fitted = set().union(*(c.keys(r) for r in train+synthetic))
    require(all(not c.keys(r)&fitted for rows in panels.values() for r in rows),'sentence leakage')
    def summary(rows,natural):
        return dict(count=len(rows), labels=dict(Counter(r['label'] for r in rows)),
                    digest=identities(rows) if natural else c.digest(c.canonical(rows)))
    manifest = dict(source=c.PROVENANCE['snli'],trace=TRACE,natural=summary(train,True),
                    synthetic=summary(synthetic,False),
                    panels={k:summary(v,k in official) for k,v in panels.items()})
    return train,synthetic,panels,manifest
