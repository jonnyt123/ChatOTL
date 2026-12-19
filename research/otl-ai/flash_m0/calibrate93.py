"""Validation-only shared entailment offsets; no test or challenge input access."""
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from recount91 import count,require

KEYS=('validation','fresh_validation')
MODES=('frozen','parent','control','conditional')
OFFSETS=tuple(range(-100,101,5))


def decode(raw,n):
    data=base64.b64decode(raw,validate=True)
    require(len(data)==n*48,'score shape')
    z=list(struct.iter_unpack('<fff',data))
    require(all(math.isfinite(v) for row in z for v in row),'finite scores')
    return {m:z[i*n:(i+1)*n] for i,m in enumerate(MODES)}


def predict(scores,high,offset):
    return [max(range(3),key=(z[0]+offset*f/100,z[1],z[2]).__getitem__)
            for z,f in zip(scores,high,strict=True)]


def baseline(panel,seed,mode):
    y,h=[list(map(int,panel[k])) for k in ('labels','high')]
    p=list(map(int,panel['seeds'][seed]['scores'][mode]['pred']))
    return y,h,p


def fit(folder):
    expected={'validation.json','baselines.json'}|{s+'_'+k+'.b64' for s in 'ab' for k in KEYS}
    require({p.name for p in folder.iterdir()}==expected,'validation-only input inventory')
    raw={p.name:p.read_bytes() for p in folder.iterdir()}
    panels=json.loads(raw['validation.json'])
    before=json.loads(raw['baselines.json'])
    require(set(panels)==set(KEYS) and set(before)=={'f91','f92'} and all(set(v)==set(KEYS) for v in before.values()),'validation-only panels')
    cells={}
    for k in KEYS:
        for s in 'ab':
            p=panels[k]
            y,h=[list(map(int,p[m])) for m in ('labels','high')]
            require(len(y)==len(h)=={'validation':9309,'fresh_validation':4500}[k],'coverage')
            z=decode(raw[s+'_'+k+'.b64'],len(y))
            matched=k=='fresh_validation'
            hist=baseline(before['f91'][k],s,'parent')
            recent=baseline(before['f92'][k],s,'clause')
            require((y,h)==hist[:2]==recent[:2],'validation identities')
            require(all(predict(z[m],h,0)==list(map(int,p['seeds'][s]['scores'][m]['pred'])) for m in MODES),'prediction identity')
            cells[k,s]=(y,h,matched,z,count(y,h,hist[2],matched),count(y,h,recent[2],matched))
    result={}
    for m in MODES[2:]:
        best=None
        eligible=0
        unchanged=None
        for offset in OFFSETS:
            reports={}
            for (k,s),(y,h,matched,z,old,recent) in cells.items():
                now=count(y,h,predict(z[m],h,offset),matched)
                reports[k+'_'+s]=dict(historical=old,f92=recent,candidate=now)
            if offset==0:unchanged=reports
            # Original F86 retention gates and F92 validation accuracy retained.
            def ok(r):
                a,b,c=r['historical'],r['f92'],r['candidate']
                return (c['correct']>=max(a['correct'],b['correct']) and c['hard']>=a['hard']
                        and c['false']<=a['false'] and c['missed']<a['missed']
                        and c.get('complete',0)>=a.get('complete',0))
            if not all(ok(r) for r in reports.values()):continue
            eligible+=1
            rec=[r['historical']['missed']-r['candidate']['missed'] for r in reports.values()]
            acc=[r['candidate']['correct']-r['historical']['correct'] for r in reports.values()]
            rank=(min(rec),min(acc),sum(acc),-abs(offset),-offset)
            if best is None or rank>best[0]:best=(rank,offset,reports)
        result[m]=dict(offset=best[1] if best else 0,qualified=best is not None,
                       eligible=eligible,tested=len(OFFSETS),validation=best[2] if best else unchanged)
    return dict(input_hashes={k:hashlib.sha256(v).hexdigest() for k,v in sorted(raw.items())},modes=result)


if __name__=='__main__':
    print(json.dumps(fit(Path(sys.argv[1])),sort_keys=True,indent=2))
