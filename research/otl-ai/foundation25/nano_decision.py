"""Pure, fail-closed Nano v1 decision logic; no training or production writes.
Reports are *inputs*, not independently established evidence by this module.
"""
import math

TARGET=2.95
PLATEAU=.0025
MAX_POST47_UPDATES=48000
TOL=1e-5

def metrics(report):
    f=report['final_fp32']
    x=(f['selection256']['bits_per_utf8_byte'],f['unseen256']['perplexity'],report['final_fresh']['perplexity'])
    if not all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in x):
        raise ValueError('nonfinite or invalid metric')
    return x

def assess(anchor, continuations):
    """anchor is F44 wide; continuations are F47 then up to two post-F47
    completed, independently retained ordinary-wide continuations, in order.
    A rejected continuation consumes budget. No stage selection on final tests.
    """
    best=anchor
    metrics(best)
    if anchor['selected_step']!=468640 or anchor['recovery_bit_exact'] is not True:
        raise ValueError('unexpected anchor')
    if len(continuations)>3:raise ValueError('continuation cap exceeded')
    prior=anchor['baseline']['unseen256']['perplexity']
    if not math.isfinite(prior) or prior<=0:raise ValueError('invalid anchor baseline')
    # F44 is the first observation in a possible two-continuation plateau.
    plateau=int((prior-metrics(anchor)[1])/prior<PLATEAU);spent=0;records=[];stop=None
    for i,r in enumerate(continuations):
        if stop is not None:raise ValueError('continuation after stopping rule')
        if r['actual_updates']!=24000 or r['parent_step']!=best['selected_step']:
            raise ValueError('unexpected training parent or budget')
        if r['config']!=anchor['config'] or r['recovery_bit_exact'] is not True:
            raise ValueError('architecture or recovery mismatch')
        if not best['selected_step']<r['selected_step']<=best['selected_step']+24000:
            raise ValueError('invalid selected step')
        prev=metrics(best);cur=metrics(r)
        base=r['baseline'];old=(base['selection256']['bits_per_utf8_byte'],base['unseen256']['perplexity'],r['baseline_fresh']['perplexity'])
        if any(not math.isclose(a,b,rel_tol=TOL,abs_tol=TOL) for a,b in zip(prev,old)):
            raise ValueError('parent metric mismatch')
        for split in ('selection256','unseen256'):
            for k in ('documents','targets'):
                if r['final_fp32'][split][k]!=anchor['final_fp32'][split][k]:raise ValueError('fixed panel mismatch')
        for k in ('documents','targets'):
            if r['final_fresh'][k]!=anchor['final_fresh'][k]:raise ValueError('regression panel mismatch')
        for k in ('documents','tokens_1028','tokens_772','excluded_ids','historical_admission'):
            if r['corpus'][k]!=anchor['corpus'][k]:raise ValueError('corpus mismatch: '+k)
        eligible=cur[0]<prev[0] and cur[2]<=prev[2]*(1+TOL)
        improvement=(prev[1]-cur[1])/prev[1]
        if i>0:spent+=r['actual_updates']
        if eligible:
            best=r
            plateau=plateau+1 if improvement<PLATEAU else 0
        else:
            plateau=0
        records.append({'step':r['selected_step'],'eligible':eligible,'relative_unseen_improvement':improvement})
        if metrics(best)[1]<=TARGET:stop='target'
        elif plateau>=2:stop='plateau'
        elif spent>=MAX_POST47_UPDATES:stop='budget'
    if not continuations:next_action='recover_foundation47'
    elif stop:next_action='freeze_candidate'
    else:next_action='eligible_for_one_bounded_continuation'
    return {'selected_step':best['selected_step'],'unseen_ppl':metrics(best)[1],
            'post47_updates_spent':spent,'post47_updates_remaining':MAX_POST47_UPDATES-spent,
            'stop_reason':stop,'next_action':next_action,'history':records,'release_qualified':False}
