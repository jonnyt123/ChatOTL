"""Paired post-run analysis. Supply F69 learning-output, F69 audit.json and F68 audit.json."""
import json
import pathlib
import sys
from corpus67 import require, filehash


def changes(before,after):
    require(len(before)==len(after)>0,'missing pairs')
    by_label={}
    seen=set()
    for (i,y,a),(j,u,b) in zip(before,after,strict=True):
        require((i,y)==(j,u) and i not in seen,'unpaired predictions')
        seen.add(i)
        c=by_label.setdefault(str(y),dict(count=0,gained=0,lost=0,retained_correct=0,both_wrong=0))
        c['count']+=1
        c['retained_correct']+=int(a==b==y)
        c['both_wrong']+=int(a!=y and b!=y)
        c['gained']+=int(a!=y and b==y)
        c['lost']+=int(a==y and b!=y)
    return by_label


def analyze(learn,audit,prior):
    f68=json.loads(prior.read_bytes())
    f69=json.loads(audit.read_bytes())
    require(filehash(prior)==f69['scope']['audit68'],'F68 pin')
    reports={}
    for arm,r in f69['reports'].items():
        path=learn/arm/'benchmark.json'
        require(filehash(path)==f69['hashes'][arm+'/benchmark.json'],'report digest')
        reports[arm]=json.loads(path.read_bytes())['panels']
        for k,panel in reports[arm].items():
            require(all(v==r['panels'][k][q] for q,v in panel.items() if q!='predictions'),'report mismatch')
    paired={}
    for label,deltas in f69['paired'].items():
        a,b=label.split(' to ')
        paired[label]={}
        for name,expected in deltas.items():
            stats=changes(reports[a][name]['predictions'],reports[b][name]['predictions'])
            require(sum(z['gained'] for z in stats.values())==expected['gains'] and
                    sum(z['lost'] for z in stats.values())==expected['losses'],'paired counts')
            paired[label][name]=stats
    history={'f67':f68['frozen_prediction_reconciliation']}
    history.update({k:r['prediction_reconciliation'] for k,r in f68['reports'].items()})
    best={k:max(h[k]['exact'] for h in history.values()) for k in history['f67']}
    results={}
    for arm,panels in reports.items():
        diff={k:panels[k]['exact']-v for k,v in best.items()}
        hans=panels['hans/test']['confusion']
        results[arm]=dict(delta_vs_panel_best=diff,all_panels_nonregression=all(v>=0 for v in diff.values()),
                          hans_nonentailment=hans[1][1],hans_entailment=hans[0][0])
    return dict(previous_panel_best=best,language_comparisons=results,paired_by_label=paired)


if __name__=='__main__':
    print(json.dumps(analyze(*map(pathlib.Path,sys.argv[1:])),indent=2))
