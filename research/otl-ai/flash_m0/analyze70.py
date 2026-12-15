"""Descriptive comparisons for the F70 audit. No fit, selection or updates."""
import json
import pathlib
import sys
from corpus67 import require,filehash

NLI=('snli/test','mnli/validation_matched','mnli/validation_mismatched')
FRESH=('snli/hard_test','paws/crossing_test')


def breakdown(panels):
    m=[panels[k]['confusion'] for k in NLI]
    confusion=[[sum(a[i][j] for a in m) for j in range(3)] for i in range(3)]
    require([sum(row) for row in confusion]==[500,500,500],'NLI panel size')
    hans=panels['hans/test']
    diag=hans['diagnostics']
    return dict(scores={k:z['exact'] for k,z in panels.items()},
                nli_confusion=confusion,nli_correct=sum(confusion[i][i] for i in range(3)),
                neutral_to_contradiction=confusion[1][2],contradiction_to_neutral=confusion[2][1],
                hans_entailment=hans['confusion'][0][0],hans_nonentailment=hans['confusion'][1][1],
                argument_swaps=diag['swapped_definite_arguments/1'],
                fresh_nli_confusion=panels[FRESH[0]]['confusion'])


def analyze(report,r69):
    current={name:breakdown(r['panels']) for name,r in report['reports'].items()}
    historical={name:breakdown(v) for name,v in report['frozen69'].items()}
    old=r69['comparison']['previous_panel_best']
    best={k:max(old[k],*(h['scores'][k] for h in historical.values())) for k in old}
    for k in FRESH:
        best[k]=max(h['scores'][k] for h in historical.values())
    for name,z in current.items():
        z['delta_vs_prior_panel_best']={k:z['scores'][k]-n for k,n in best.items()}
        z['all_panel_totals_nonregressing']=all(n>=0 for n in z['delta_vs_prior_panel_best'].values())
    for name,pairs in report['paired'].items():
        before,after=name.split(' to ')
        baseline=historical[before[4:]] if before.startswith('f69_') else current[before]
        for k,q in pairs.items():
            require(q['gains']-q['losses']==q['net']==current[after]['scores'][k]-baseline['scores'][k],'gain accounting')
    return dict(prior_panel_best=best,f69=historical,f70=current)


if __name__=='__main__':
    audit,prior=map(pathlib.Path,sys.argv[1:])
    report=json.loads(audit.read_bytes())
    require(filehash(prior)==report['scope']['parent'],'wrong F69 closure')
    print(json.dumps(analyze(report,json.loads(prior.read_bytes())),indent=2))
