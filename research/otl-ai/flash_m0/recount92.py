"""Independent raw-score recount against both pinned baselines."""
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from recount91 import count,SIZES as PAST,require
from gates92 import gates

SIZES=dict(PAST,f92=2304)
MODES=('frozen','parent','rehearse','clause')


def replay(folder,old_path):
    old_raw=old_path.read_bytes()
    require(hashlib.sha256(old_raw).hexdigest()=='ca8f7681bef9b0abe75595a6fa55e1677285f7e356b1189e2292cdd4f4b37d46','F91 pin')
    old=json.loads(old_raw)['panels']
    data=json.loads((folder/'results.json').read_bytes())
    require(data['training_updates']==2432 and data['positions']==17432576 and
            data['audit_updates']==0 and data['promotion'] is False and
            0<data['arm_cpu_seconds']<3600,'budget')
    require(set(data['panels'])==set(SIZES),'panel coverage')
    totals=0
    result={s:{m:dict(historical={},continuation={}) for m in MODES[2:]} for s in 'ab'}
    hashes={}
    for k,n in SIZES.items():
        panel=data['panels'][k]
        y,h=[list(map(int,panel[m])) for m in ('labels','high')]
        require(len(y)==len(h)==n and set(y)=={0,1,2} and set(h)<={0,1},'labels')
        if k!='f92':
            require(all(panel[m]==old[k][m] for m in ('labels','high')),'historical labels')
        for seed in 'ab':
            path=folder/(seed+'_'+k+'.b64')
            raw=path.read_bytes()
            hashes[path.name]=hashlib.sha256(raw).hexdigest()
            scores=base64.b64decode(raw,validate=True)
            require(len(scores)==48*n,'FP32 size')
            values=list(struct.iter_unpack('<fff',scores))
            require(all(math.isfinite(v) for row in values for v in row),'finite scores')
            pred={}
            for i,m in enumerate(MODES):
                p=[max(range(3),key=z.__getitem__) for z in values[n*i:n*(i+1)]]
                ref=panel['seeds'][seed]['scores'][m]
                require(''.join(map(str,p))==ref['pred'] and sum(a==b for a,b in zip(y,p))==ref['correct'],'predictions')
                pred[m]=p
                totals+=n
            if k!='f92':
                require(''.join(map(str,pred['parent']))==old[k]['seeds'][seed]['scores']['contrast']['pred'],'F91 identity')
            for m in MODES[2:]:
                baselines={'continuation':pred['parent']}
                if k!='f92':
                    baselines['historical']=list(map(int,old[k]['seeds'][seed]['scores']['parent']['pred']))
                matched=k in ('matched','fresh_validation','fresh_test','f90','f91','f92')
                for key,a in baselines.items():
                    b=pred[m]
                    fixed=sum(t!=p and t==q for t,p,q in zip(y,a,b))
                    lost=sum(t==p and t!=q for t,p,q in zip(y,a,b))
                    report=dict(parent=count(y,h,a,matched),calibrated=count(y,h,b,matched),
                                change=dict(fixed=fixed,lost=lost,delta=fixed-lost))
                    require(report==data['comparison'][seed][m][key][k],'metric recount')
                    result[seed][m][key][k]=report
    for seed,models in result.items():
        for m,report in models.items():
            report['failed_checks']=gates(report['historical'],report['continuation'])
            require(report==data['comparison'][seed][m],'gate recount')
    return dict(predictions=totals,hashes=hashes,optimizer_updates=0,promotion=False,comparison=result)


if __name__=='__main__':
    print(json.dumps(replay(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
