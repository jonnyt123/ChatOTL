"""Standard-library paired verification of F84 inference records. No model access."""
import json
import math
from pathlib import Path
import sys
from corpus67 import require

SIZES = dict(validation=9309,test=8641,action=9216,challenge=2304,
             action_clauses=9216,challenge_clauses=2304)
MODES = ('frozen','natural','transfer')


def stats(labels,pred,mask):
    matrix = [[0]*3 for _ in range(3)]
    for y,k,active in zip(labels,pred,mask,strict=True):
        if active=='1':
            matrix[int(y)][int(k)]+=1
    n = sum(map(sum,matrix))
    exact = sum(matrix[i][i] for i in range(3))
    require(n>0,'empty group')
    return dict(n=n,correct=exact,accuracy=exact/n,confusion=matrix)


def paired(labels,base,pred,mask):
    fixed = lost = 0
    for y,b,k,use in zip(labels,base,pred,mask,strict=True):
        if use=='1':
            fixed += b!=y and k==y
            lost += b==y and k!=y
    return dict(fixed=fixed,lost=lost,delta=fixed-lost)


def compare(records):
    require(set(records)==set(SIZES),'panels')
    result = {}
    for name,size in SIZES.items():
        panel = records[name]
        y,high = panel['labels'],panel['high']
        require(len(y)==len(high)==size and set(y)==set('012') and set(high)<=set('01'),'inputs')
        if name.endswith('_clauses'):
            require(y==records[name[:-8]]['labels'],'synthetic labels')
        require(set(panel['seeds'])=={'a','b'},'seeds')
        groups = {name:'1'*size}
        if name in ('validation','test'):
            require(high.count('1')=={'validation':1018,'test':980}[name],'overlap')
            groups[name+'_high']=high
        for seed,z in panel['seeds'].items():
            require(0<=z['max_delta']<=2e-5 and set(z['scores'])==set(MODES),'precision or modes')
            predictions = {}
            for mode,r in z['scores'].items():
                v = r['pred']
                require(len(v)==size and set(v)<=set('012') and math.isfinite(r['nll'])
                        and r['nll']>=0,'scores')
                require(stats(y,v,groups[name])['correct']==r['correct'],'count')
                predictions[mode] = v
            for key,mask in groups.items():
                metrics = {m:stats(y,v,mask) for m,v in predictions.items()}
                if key==name:
                    for m in MODES:
                        metrics[m]['nll']=z['scores'][m]['nll']
                changes = {}
                for base in ('frozen','natural'):
                    q = paired(y,predictions[base],predictions['transfer'],mask)
                    require(q['delta']==metrics['transfer']['correct']-metrics[base]['correct'],'paired totals')
                    changes[base]=q
                result.setdefault(key,{})[seed]=dict(metrics=metrics,transfer_vs=changes)
    return result


if __name__=='__main__':
    raw = json.loads(Path(sys.argv[1]).read_bytes())
    print(json.dumps(compare(raw['panels']),indent=2,allow_nan=False))
