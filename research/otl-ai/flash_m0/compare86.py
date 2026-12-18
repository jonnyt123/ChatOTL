"""Standard-library paired verification of F86 inference records. No model access."""
import json
import math
from pathlib import Path
import sys
from corpus67 import require

from compare84 import stats,paired
from compare85 import SIZES,triplets

MODES = ('frozen','parent','control','balanced')


def binary(matrix):
    positive = sum(matrix[0])
    negative = sum(map(sum,matrix[1:]))
    missed = positive-matrix[0][0]
    false = matrix[1][0]+matrix[2][0]
    require(min(positive,negative)>0,'binary support')
    return dict(false_entailment=false,missed_entailment=missed,
                swaps=matrix[1][2]+matrix[2][1],
                balanced_accuracy=1-.5*(missed/positive+false/negative))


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
            groups[name+'_hard']=''.join(str(int(h=='1' and label!='0')) for h,label in zip(high,y))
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
                if key=='matched':
                    for m in MODES:
                        metrics[m]['complete_triplets'] = triplets(y,predictions[m])
                if key in ('validation_high','test_high'):
                    for m in MODES:
                        metrics[m]['binary'] = binary(metrics[m]['confusion'])
                changes = {}
                for base in ('frozen','parent','control'):
                    q = paired(y,predictions[base],predictions['balanced'],mask)
                    require(q['delta']==metrics['balanced']['correct']-metrics[base]['correct'],'paired totals')
                    changes[base]=q
                result.setdefault(key,{})[seed]=dict(metrics=metrics,balanced_vs=changes)
    return result


if __name__=='__main__':
    raw = json.loads(Path(sys.argv[1]).read_bytes())
    print(json.dumps(compare(raw['panels']),indent=2,allow_nan=False))
