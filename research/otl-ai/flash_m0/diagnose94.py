"""Paired natural-panel error identities without redistributing SNLI sentences."""
import json
from pathlib import Path
import sys
from audit94 import verify_identities
from recount91 import require


def diagnose(folder):
    data=json.loads((folder/'results.json').read_bytes())['panels']['f94']
    ids=json.loads((folder/'f94-identities.json').read_bytes())
    verify_identities(ids,data['labels'])
    y=list(map(int,data['labels']))
    h=list(map(int,data['high']))
    result={}
    for s,z in data['seeds'].items():
        out={}
        base=list(map(int,z['scores']['parent']['pred']))
        for m in ('control','context'):
            p=list(map(int,z['scores'][m]['pred']))
            groups={}
            for label in range(3):
                for high in range(2):
                    idx=[i for i,t in enumerate(y) if t==label and high==h[i]]
                    fixed=[ids[i]['index'] for i in idx if base[i]!=y[i]==p[i]]
                    lost=[ids[i]['index'] for i in idx if base[i]==y[i]!=p[i]]
                    groups[f'{label}_{high}']=dict(n=len(idx),fixed=fixed,lost=lost,
                        persistent=sum(base[i]!=y[i] and p[i]!=y[i] for i in idx),
                        retained=sum(base[i]==y[i] and p[i]==y[i] for i in idx))
            regained=[];regressed=[]
            for i in range(0,len(y),3):
                a=base[i:i+3]==y[i:i+3];b=p[i:i+3]==y[i:i+3]
                if not a and b:regained.append(ids[i]['group'])
                if a and not b:regressed.append(ids[i]['group'])
            require(sum(len(v['fixed'])-len(v['lost']) for v in groups.values())==
                    z['scores'][m]['correct']-z['scores']['parent']['correct'],'paired delta')
            out[m]=dict(groups=groups,complete_regained=regained,complete_regressed=regressed)
        result[s]=out
    return result


if __name__=='__main__':
    print(json.dumps(diagnose(Path(sys.argv[1])),sort_keys=True,indent=2))
