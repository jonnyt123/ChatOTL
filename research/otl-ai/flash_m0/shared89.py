"""Fit one score blend and one binary decision rule across both seeds."""
import json
import sys
from pathlib import Path
import numpy as np
from calibrate88 import WEIGHTS,OFFSETS,history_from,load_panel,require

# Hundredths of log-score. Zero preserves the parent's high-overlap decision.
LIMITS = (0,10,25,50,100,None)
VALID = ('validation','fresh_validation')


def read(old,new,history,key):
    if key.startswith('fresh_'):
        return load_panel(new,json.loads((new/'metadata.json').read_bytes()),key)
    return load_panel(old,history_from(history),key)


def features(panel,seed):
    y,h,z = panel
    x = np.asarray([z[seed][k] for k in ('parent','mild','guarded')],dtype=np.float64)
    margin = x[0,:,0]-x[0,:,1:].max(axis=1)
    return np.array(y),np.array(h,dtype=bool),x,margin,x[0].argmax(axis=1)


def blend(x,w):
    return (x[0]*w[0]+x[1]*w[1]+x[2]*w[2])/4


def decision(data,z,limit,offset):
    _,h,_,margin,parent = data
    p = z.argmax(axis=1)
    use = h if limit is None else h & (np.abs(margin)<limit/100)
    p[h] = parent[h]
    q = z[use].copy()
    q[:,0] -= offset/100
    p[use] = q.argmax(axis=1)
    return p


def summary(data,p,matched):
    y,h,_,_,_ = data
    hit = p==y
    return dict(correct=int(hit.sum()),false=int((h&(p==0)&(y!=0)).sum()),
                missed=int((h&(p!=0)&(y==0)).sum()),hard=int((h&hit&(y!=0)).sum()),
                complete=int(hit.reshape(-1,3).all(axis=1).sum()) if matched else 0)


def qualify(base,now):
    return all(now[k]>=base[k] for k in ('correct','hard','complete')) and all(
        now[k]<=base[k] for k in ('false','missed'))


def search(panels):
    require(set(panels)==set(VALID),'validation only')
    require(len(panels['validation'][0])==9309 and sum(panels['validation'][1])==1018,'historical')
    labels = panels['fresh_validation'][0]
    require(len(labels)>=300 and labels==[0,1,2]*(len(labels)//3),'matched')
    cells = {(key,s):features(panel,s) for key,panel in panels.items() for s in 'ab'}
    base = {k:summary(d,d[-1],k[0]=='fresh_validation') for k,d in cells.items()}
    best = None
    passed = tested = 0
    for w in WEIGHTS:
        combined = {k:blend(d[2],w) for k,d in cells.items()}
        for limit in LIMITS:
            for offset in (OFFSETS if limit!=0 else (0,)):
                tested += 1
                now = {}
                for k,d in cells.items():
                    p = decision(d,combined[k],limit,offset)
                    now[k] = summary(d,p,k[0]=='fresh_validation')
                    if not qualify(base[k],now[k]):
                        break
                else:
                    passed += 1
                    gains = [(now[k]['correct']-base[k]['correct'])/len(d[0]) for k,d in cells.items()]
                    recovery = [base[k]['missed']-now[k]['missed'] for k in cells]
                    rank = (min(base[('validation',s)]['missed']-now[('validation',s)]['missed'] for s in 'ab'),min(gains),sum(gains),sum(recovery),
                            -abs(offset),-sum(i>0 for i in w))
                    if best is None or rank>best[0]:
                        best = rank,dict(weights=list(w),limit=limit,offset=offset),now
    require(best is not None,'parent fallback')
    def pack(values):
        return {key+'_'+seed:v for (key,seed),v in values.items()}
    return dict(policy=best[1],parent=pack(base),selected=pack(best[2]),tested=tested,passed=passed)


def main(old,new,history,out):
    r = search({k:read(old,new,history,k) for k in VALID})
    print('F89_FIT',r['policy'],r['tested'],r['passed'])
    out.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
