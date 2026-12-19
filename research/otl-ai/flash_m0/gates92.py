"""Unchanged F91 qualification gates, plus preservation of the F91 role gain."""
from audit88 import failures

def gates(historical,continuation):
    bad=failures(historical)
    for k in ('fresh_validation','fresh_test','f90','f91'):
        a,b=[historical[k][m] for m in ('parent','calibrated')]
        for metric in ('hard','complete'):
            if b[metric]<a[metric]:bad.append(k+'_'+metric)
        if b['false']>a['false']:bad.append(k+'_false')
        if b['missed']>=a['missed']:bad.append(k+'_missed')
    if historical['f91']['change']['delta']<=0:
        bad.append('f91_no_gain')
    for k in ('f90','f91','f92'):
        a,b=[continuation[k][m] for m in ('parent','calibrated')]
        for metric in ('correct','complete'):
            if b[metric]<a[metric]:bad.append(k+'_F91_'+metric)
        if k=='f92':
            for metric in ('false','missed'):
                if b[metric]>a[metric]:bad.append(k+'_'+metric)
            if b['hard']<a['hard']:bad.append(k+'_hard')
            if b['correct']<=a['correct']:bad.append(k+'_no_gain')
    return bad
