"""Secondary validation experiment using only disagreements between frozen seeds."""
import sys
import json
from pathlib import Path
import numpy as np
from shared89 import VALID,features,read,qualify,summary,require

# Combine a seed's parent with evidence from the other seed. At most half
# of the weight may come from the other seed. Leave agreements untouched.
MIX = (0,10,20,30,40,50)
SOURCES = ('parent','mild','guarded')
SHIFTS = tuple(range(-30,31,5))


def vote(d,peer,ratio,shift):
    _,high,x,_,parent = d
    disagree = peer.argmax(axis=1)!=parent
    z = (100-ratio)*x[0]+ratio*peer
    z[high,0] -= shift
    return np.where(disagree,z.argmax(axis=1),parent)


def fit(panels):
    require(set(panels)==set(VALID),'validation only')
    require(len(panels['validation'][0])==9309 and len(panels['fresh_validation'][0])==4500,'coverage')
    data = {(k,s):features(panels[k],s) for k in VALID for s in 'ab'}
    base = {k:summary(d,d[-1],k[0]==VALID[1]) for k,d in data.items()}
    kept = tested = 0
    best = None
    for i,source in enumerate(SOURCES):
        for ratio in MIX:
            if not ratio and i:
                continue
            for shift in SHIFTS if ratio else (0,):
                tested += 1
                rows = {}
                for (k,s),d in data.items():
                    peer = data[k,'b' if s=='a' else 'a'][2][i]
                    p = vote(d,peer,ratio,shift)
                    r = summary(d,p,k==VALID[1])
                    if not qualify(base[k,s],r):
                        break
                    rows[k,s] = r
                else:
                    kept += 1
                    gains = [(r['correct']-base[k]['correct'])/len(data[k][0]) for k,r in rows.items()]
                    rank = (min(base[k]['missed']-r['missed'] for k,r in rows.items()),
                            min(gains),sum(gains),-abs(shift),-ratio)
                    if best is None or rank>best[0]:
                        best = rank,dict(source=source,ratio=ratio,shift=shift),rows
    require(best is not None,'fallback')
    return dict(policy=best[1],passed=kept,tested=tested,
                validation={k+'_'+s:r for (k,s),r in best[2].items()})


if __name__=='__main__':
    old,new,history,out = map(Path,sys.argv[1:])
    out.write_text(json.dumps(fit({k:read(old,new,history,k) for k in VALID}),indent=2)+'\n')
