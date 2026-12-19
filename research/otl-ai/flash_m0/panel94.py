"""Fresh licensed natural matched-premise evaluation. No model scores enter selection."""
import json
from pathlib import Path
from panel89 import select,identities,c,require
from panel90 import build as f90
from panel91 import rows
from panel92 import build as f92


def fresh_new(root,cache,natural,aux,panels,prior_fresh):
    path=Path(cache)/'snli.zip'
    trace=json.loads((Path(root)/'context_control_a/trace.json').read_bytes())
    ids={i for batch in trace for src,i,_ in batch if src=='snli'}
    require(len(ids)==17484,'trace')
    blocked,groups=c.quarantine(r for r in c.snli_rows(path,'train') if r['index'] in ids)
    for rs in (natural,panels['matched'],c.snli_rows(path,'validation'),c.snli_rows(path,'test'),*prior_fresh.values()):
        s,g=c.quarantine(rs)
        blocked.update(s);groups.update(g)
    for r in aux+panels['action']+panels['challenge']+f90()+rows('fit')+rows('test')+f92():
        blocked.update(c.keys(r))
    selected=select(c.snli_rows(path,'train'),blocked,groups,cap=300)
    out=[]
    for k,rs in sorted(selected.items()):
        s,g=c.quarantine(rs)
        require(len(rs)==900 and len(s)==1200 and len(g)==300,'coverage')
        require(not (s&blocked or g&groups),'isolated identities')
        require([r['label'] for r in rs]==[0,1,2]*300,'matched labels')
        require(all(r['source']=='snli' and r['split']=='train' for r in rs),'research source')
        blocked.update(s);groups.update(g);out.extend(rs)
    require(len(out)==1800,'F94 panel')
    print('F94_PANEL',len(out),identities(out),flush=True)
    return out
