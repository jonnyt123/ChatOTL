"""Compare F71 against immutable F70. Run with audit.json and F70 result.json."""
import json
import pathlib
import sys
from analyze70 import breakdown
from corpus67 import require,filehash


def compact(report):
    z=breakdown(report['panels'])
    role=report['structural']['groups']
    h=report['panels']['hans/test']['diagnostics']
    z.update(crossing_entailment=h['crossing/0'],crossing_nonentailment=h['crossing/1'],
             role_comparisons=role,triplets=report['triplets'])
    return z


def independent_totals(baseline,after,pairs):
    require(set(pairs)==set(baseline)==set(after),'panel mismatch')
    for key,delta in pairs.items():
        gain=sum(q['gained'] for q in delta['labels'].values())
        loss=sum(q['lost'] for q in delta['labels'].values())
        require(delta['gains']==gain and delta['losses']==loss and
                delta['net']==gain-loss==after[key]-baseline[key],'pair accounting')


def analyze(report,parent):
    current={k:compact(r) for k,r in report['reports'].items()}
    frozen={k:compact(r) for k,r in report['frozen70'].items()}
    for name,b in parent['reports'].items():
        for key,r in b['panels'].items():
            require(r['prediction_sha256']==report['frozen70'][name]['panels'][key]['prediction_sha256'],
                    'historical prediction drift')
    prior=parent['comparison']['prior_panel_best']
    best={key:max(prior.get(key,0),*(r['scores'][key] for r in frozen.values()))
          for key in frozen['context_split']['scores']}
    for z in current.values():
        z['delta_vs_prior_panel_best']={k:z['scores'][k]-v for k,v in best.items()}
        z['all_panel_totals_nonregressing']=all(n>=0 for n in z['delta_vs_prior_panel_best'].values())
    for comparison,pairs in report['paired'].items():
        before,after=comparison.split(' to ')
        source=frozen[before[4:]] if before.startswith('f70_') else current[before]
        independent_totals(source['scores'],current[after]['scores'],pairs)
    return dict(prior_panel_best=best,f70=frozen,f71=current)


if __name__=='__main__':
    audit,prior=map(pathlib.Path,sys.argv[1:])
    report=json.loads(audit.read_bytes())
    require(filehash(prior)==report['scope']['parent'],'F70 closure')
    print(json.dumps(analyze(report,json.loads(prior.read_bytes())),indent=2))
