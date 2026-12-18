"""Report within-seed tradeoffs. No operational promotion or model selection."""
from corpus67 import require
from diagnostics85 import transitions


def retention(panels,results):
    report = {}
    for name in ('validation','test'):
        p = panels[name]
        hard = results[name+'_hard']
        high = results[name+'_high']
        for base in ('parent','control'):
            pair = {}
            for seed in ('a','b'):
                scores = p['seeds'][seed]['scores']
                a,b = [scores[m]['pred'] for m in (base,'balanced')]
                rows = transitions(p['labels'],p['high'],a,b)
                ref = hard[seed]['balanced_vs'][base]
                for k in ('fixed','lost'):
                    require(sum(n for r in rows.values() for label,n in r.items() if label.startswith(k))
                            ==ref[k],'paired transition')
                first,second = [high[seed]['metrics'][m]['binary'] for m in (base,'balanced')]
                delta = {k:second[k]-first[k] for k in first}
                require(ref['delta']==-delta['false_entailment']-delta['swaps'],'hard errors')
                total = results[name][seed]['balanced_vs'][base]['delta']
                matched = results['matched'][seed]['metrics']
                complete = matched['balanced']['complete_triplets']-matched[base]['complete_triplets']
                pair[seed] = dict(changes=rows,binary_delta=delta,overall_delta=total,
                                  complete_triplet_delta=complete,hard_delta=ref['delta'],
                                  fewer_false_entailments_with_retention=(
                                      delta['false_entailment']<0 and ref['delta']>0 and
                                      total>=0 and complete>=0 and delta['balanced_accuracy']>=0))
            report[name+'_vs_'+base] = pair
    return report
