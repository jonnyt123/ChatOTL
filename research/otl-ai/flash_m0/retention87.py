"""Require true-entailment recovery without loss of hard-pair or matched accuracy."""
from compare87 import ARMS


def check(results):
    report = {}
    for seed in 'ab':
        for arm in ARMS:
            delta = {}
            for name in ('validation','test'):
                pair = results[name+'_high'][seed]['metrics']
                for key in ('false_entailment','missed_entailment'):
                    delta[name+'_'+key] = pair[arm]['binary'][key]-pair['parent']['binary'][key]
            for panel in ('validation','test','validation_hard','test_hard','matched',
                          'action','action_clauses','challenge','challenge_clauses'):
                pair = results[panel][seed]['metrics']
                delta[panel] = pair[arm]['correct']-pair['parent']['correct']
                if panel=='matched':
                    delta['complete_groups'] = pair[arm]['complete_triplets']-pair['parent']['complete_triplets']
            failures = [k for k,v in delta.items() if (
                v>=0 if k.endswith('missed_entailment') else
                v>0 if k.endswith('false_entailment') else v<0)]
            report[seed+'_'+arm] = dict(delta=delta,failed_checks=failures,retained=not failures)
    return report
