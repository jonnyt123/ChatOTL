"""Standard-library audit of score bytes, prediction records and paired metrics."""
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def require(ok,message):
    if not ok:
        raise ValueError(message)


SIZES = dict(validation=9309,test=8641,matched=900,action=9216,action_clauses=9216,
             challenge=2304,challenge_clauses=2304,fresh_validation=4500,
             fresh_test=4500,f90=3072,f91=1152)
MODES=('frozen','parent','ce','contrast')


def count(y,h,p,matched):
    confusion=[[0]*3 for _ in range(3)]
    high=[[0]*3 for _ in range(3)]
    for a,b,f in zip(y,p,h,strict=True):
        confusion[a][b]+=1
        if f:
            high[a][b]+=1
    out=dict(correct=sum(confusion[i][i] for i in range(3)),
             false=high[1][0]+high[2][0],missed=high[0][1]+high[0][2],
             hard=high[1][1]+high[2][2],high_confusion=high,confusion=confusion)
    if matched:
        require(all(sorted(y[i:i+3])==[0,1,2] for i in range(0,len(y),3)),'triplet labels')
        out['complete']=sum(y[i:i+3]==p[i:i+3] for i in range(0,len(y),3))
    return out


def replay(folder):
    data=json.loads((folder/'results.json').read_bytes())
    require(data['training_updates']==2432 and data['positions']==9961472 and
            data['audit_updates']==0 and data['promotion'] is False and
            0<data['arm_cpu_seconds']<3600,'budget')
    require(set(data['panels'])==set(SIZES),'panel coverage')
    totals=0
    report={}
    hashes={}
    for k,n in SIZES.items():
        panel=data['panels'][k]
        y,h=[list(map(int,panel[m])) for m in ('labels','high')]
        require(len(y)==len(h)==n and set(y)=={0,1,2} and set(h)<={0,1},'labels')
        for seed in 'ab':
            path=folder/(seed+'_'+k+'.b64')
            raw=path.read_bytes()
            hashes[path.name]=hashlib.sha256(raw).hexdigest()
            scores=base64.b64decode(raw,validate=True)
            require(len(scores)==48*n,'FP32 size')
            values=list(struct.iter_unpack('<fff',scores))
            require(all(math.isfinite(v) for row in values for v in row),'score finite')
            mode_preds={}
            for i,m in enumerate(MODES):
                p=[max(range(3),key=z.__getitem__) for z in values[n*i:n*(i+1)]]
                ref=panel['seeds'][seed]['scores'][m]
                require(''.join(map(str,p))==ref['pred'] and sum(a==b for a,b in zip(y,p))==ref['correct'],'predictions')
                mode_preds[m]=p
                totals+=n
            for m in ('ce','contrast'):
                a,b=mode_preds['parent'],mode_preds[m]
                reference=data['comparison'][seed][m]['panels'][k]
                matched=k in ('matched','fresh_validation','fresh_test','f90','f91')
                require(count(y,h,a,matched)==reference['parent'] and
                        count(y,h,b,matched)==reference['calibrated'],'metric recount')
                fixed=sum(t!=p and t==q for t,p,q in zip(y,a,b))
                lost=sum(t==p and t!=q for t,p,q in zip(y,a,b))
                require(reference['change']==dict(fixed=fixed,lost=lost,delta=fixed-lost),'paired recount')
                report.setdefault(seed,{}).setdefault(m,{})[k]=reference
    return dict(predictions=totals,hashes=hashes,optimizer_updates=0,promotion=False,panels=report)


if __name__=='__main__':
    print(json.dumps(replay(Path(sys.argv[1])),sort_keys=True,indent=2))
