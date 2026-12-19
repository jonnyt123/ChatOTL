"""Standard-library paired verification of F87 inference records. No model access."""
import json
import math
from pathlib import Path
import sys
from corpus67 import require

from compare84 import stats,paired
from compare85 import SIZES,triplets

from compare86 import binary
from plan87 import MODES as ARMS

MODES = ('frozen','parent')+ARMS


def flips(y,mask,before,after):
    out = {k:dict(recovered=0,lost=0) for k in ('entailment','non_entailment')}
    for label,use,a,b in zip(y,mask,before,after,strict=True):
        if use!='1' or (a=='0')==(b=='0'):
            continue
        row = out['entailment' if label=='0' else 'non_entailment']
        row['recovered' if (label=='0')==(b=='0') else 'lost'] += 1
    return out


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
                for base,arm in [('parent','mild'),('parent','guarded'),('mild','guarded')]:
                    q = paired(y,predictions[base],predictions[arm],mask)
                    require(q['delta']==metrics[arm]['correct']-metrics[base]['correct'],'paired totals')
                    if key in ('validation_high','test_high'):
                        moves = flips(y,mask,predictions[base],predictions[arm])
                        for label,k in [('entailment','missed_entailment'),('non_entailment','false_entailment')]:
                            require(moves[label]['lost']-moves[label]['recovered']==
                                    metrics[arm]['binary'][k]-metrics[base]['binary'][k],'binary change')
                        q['binary'] = moves
                    changes[arm+'_vs_'+base]=q
                result.setdefault(key,{})[seed]=dict(metrics=metrics,changes=changes)
    return result


if __name__=='__main__':
    raw = json.loads(Path(sys.argv[1]).read_bytes())
    print(json.dumps(compare(raw['panels']),indent=2,allow_nan=False))
