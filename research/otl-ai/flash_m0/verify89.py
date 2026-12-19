"""Independent scalar evaluation of a fixed, validation-selected disagreement rule."""
import json
from pathlib import Path
import sys
from audit89 import identities,KEYS,SIZES,gates,metrics,paired
from calibrate88 import winner,digest,require
from consensus89 import vote,features,SOURCES,VALID,read,fit

PIN = '00aa67598e775271d825872b6e26220812642435a9c995d08feaf0d96460b574'


def scalar(parent,other,h,ratio,shift):
    a,b = winner(parent),winner(other)
    if a==b:
        return a
    values = [(100-ratio)*x+ratio*y for x,y in zip(parent,other,strict=True)]
    values[0] -= shift*h
    return winner(values)


def verify(old,new,history,path,out):
    require(digest(path.read_bytes())==PIN,'policy hash')
    frozen = json.loads(path.read_bytes())
    require(fit({k:read(old,new,history,k) for k in VALID})==frozen,'selection replay')
    rule = frozen['policy']
    result = {s:{} for s in 'ab'}
    consistency = {}
    for k in (*SIZES,*KEYS):
        panel = read(old,new,history,k)
        y,h,z = panel
        require(len(y)==SIZES.get(k,4500),'coverage')
        pred = {}
        for s,t in [('a','b'),('b','a')]:
            x,peer = z[s]['parent'],z[t][rule['source']]
            p = [scalar(a,b,flag,rule['ratio'],rule['shift']) for a,b,flag in zip(x,peer,h,strict=True)]
            check = vote(features(panel,s),features(panel,t)[2][SOURCES.index(rule['source'])],
                         rule['ratio'],rule['shift'])
            require(p==check.tolist(),'scalar verification')
            base = list(map(winner,x))
            pred[s] = dict(parent=base,calibrated=p)
            row = {m:metrics(y,h,v) for m,v in pred[s].items()}
            if k in (*KEYS,'matched'):
                require(y==[0,1,2]*(len(y)//3),'triplets')
                for m,v in pred[s].items():
                    row[m]['complete'] = sum(v[i:i+3]==[0,1,2] for i in range(0,len(y),3))
            row['change'] = paired(y,base,p)
            require(row['change']['delta']==row['calibrated']['correct']-row['parent']['correct'],'delta')
            result[s][k] = row
        consistency[k] = {m:sum(a==b for a,b in zip(pred['a'][m],pred['b'][m],strict=True))
                          for m in ('parent','calibrated')}
        print('F89_PEER',k,len(y),consistency[k])
    data = dict(selection=frozen,inventory=identities(new),panels=result,agreement=consistency,
                failed_checks={s:gates(r) for s,r in result.items()},optimizer_updates=0,promotion=False)
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
