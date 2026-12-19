"""Hold out complete SNLI triplets by image before fitting a shared policy."""
import json
from pathlib import Path
from corpus84 import eligible,overlap,identities,c,require

KEYS = ('fresh_validation','fresh_test')


def split(image):
    return KEYS[int(c.digest(('F89/'+image).encode())[:8],16)%2]


def select(stream,blocked,groups,cap=1500):
    pending = {}
    candidates = []
    for r in stream:
        require((r['source'],r['split'])==('snli','train'),'SNLI source')
        g = c.groupkey(r)
        if not g or g in groups or not eligible(r) or c.keys(r)&blocked:
            continue
        key = (g,r['a'])
        labels = pending.setdefault(key,{})
        labels.setdefault(r['label'],r)
        if len(labels)!=3:
            continue
        rows = [labels[i] for i in range(3)]
        del pending[key]
        if len(set.union(*(c.keys(q) for q in rows)))!=4:
            continue
        # Prefer overlap-rich groups without looking at model outputs.
        candidates.append((-sum(map(overlap,rows)),rows[0]['index'],rows))
    used,images = set(blocked),set(groups)
    panels = {k:[] for k in KEYS}
    for _,_,rows in sorted(candidates,key=lambda x:x[:2]):
        g = c.groupkey(rows[0])
        dest = panels[split(rows[0]['group'])]
        keys = set.union(*(c.keys(q) for q in rows))
        if g in images or keys&used or len(dest)>=3*cap:
            continue
        dest.extend(rows)
        images.add(g)
        used.update(keys)
    return panels


def fresh(root,cache,train,aux,old):
    path = Path(cache)/'snli.zip'
    trace = json.loads((Path(root)/'context_control_a/trace.json').read_bytes())
    ids = {i for batch in trace for src,i,_ in batch if src=='snli'}
    require(len(ids)==17484,'trace')
    blocked,groups = c.quarantine(r for r in c.snli_rows(path,'train') if r['index'] in ids)
    for rows in (train,old['matched'],c.snli_rows(path,'validation'),c.snli_rows(path,'test')):
        s,g = c.quarantine(rows)
        blocked.update(s)
        groups.update(g)
    for row in aux+old['action']+old['challenge']:
        blocked.update(c.keys(row))
    panels = select(c.snli_rows(path,'train'),blocked,groups)
    for k,rows in panels.items():
        s,g = c.quarantine(rows)
        require(len(rows)>=300 and len(rows)==3*len(g) and len(s)==4*len(g),'coverage')
        require(not (s&blocked or g&groups),'overlap with prior images or sentences')
        blocked.update(s)
        groups.update(g)
        print('F89_PANEL',k,len(rows),[sum(map(overlap,rows[i::3])) for i in range(3)],identities(rows),flush=True)
    return panels
