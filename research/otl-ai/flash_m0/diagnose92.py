"""Break the held-out coordinated-clause benchmark down by grammar and label."""
import json
from pathlib import Path
import sys
from panel92 import build
from recount91 import count
from recount92 import require


def report(path):
    data=json.loads(path.read_bytes())['panels']['f92']
    rows=build()
    y=list(map(int,data['labels']))
    h=list(map(int,data['high']))
    require(y==[r['label'] for r in rows],'held-out order')
    groups={'fronted':lambda r:r['a'].startswith('While '),
            'trailing':lambda r:not r['a'].startswith('While '),
            'active_query':lambda r:' being ' not in r['b'],
            'passive_query':lambda r:' being ' in r['b'],
            'past':lambda r:' was ' in r['b'],
            'present':lambda r:' is ' in r['b']}
    out={}
    for seed in 'ab':
        out[seed]={}
        for mode,z in data['seeds'][seed]['scores'].items():
            p=list(map(int,z['pred']))
            m={}
            for name,filter_ in groups.items():
                ids=[i for i,r in enumerate(rows) if filter_(r)]
                v=count([y[i] for i in ids],[h[i] for i in ids],[p[i] for i in ids],True)
                m[name]=dict(n=len(ids),**v)
            for a,b in [('fronted','trailing'),('active_query','passive_query'),('past','present')]:
                require(m[a]['correct']+m[b]['correct']==z['correct'],'partition recount')
            out[seed][mode]=m
    return out


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),sort_keys=True,indent=2))
