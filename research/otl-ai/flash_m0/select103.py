"""F101 validation-only objective lock, including independent fresh validation."""
from recount91 import require,count
KEYS=('validation','fresh_validation','mnli_validation','f98_validation','f99_validation','f100_validation','f101_validation','f102_validation','f103_validation')
MODES=('parent','control','neutral')


def choose(records):
    require(set(records)==set(KEYS),'validation only')
    overview={m:dict(neutral_gain=0,correct_gain=0,failures=[]) for m in MODES[1:]}
    for key in KEYS:
        p=records[key];y,h=[list(map(int,p[x])) for x in ('labels','high')]
        for s in 'ab':
            scores=p['seeds'][s]['scores']
            m={name:count(y,h,list(map(int,scores[name]['pred'])),False) for name in MODES}
            a=m['parent']
            for mode in MODES[1:]:
                b=m[mode];z=overview[mode]
                for label in range(3):
                    if b['confusion'][label][label]<a['confusion'][label][label]:
                        z['failures'].append(f'{s}/{key}/class{label}')
                if b['missed']>a['missed']:z['failures'].append(f'{s}/{key}/missed')
                if b['false']>a['false']:z['failures'].append(f'{s}/{key}/false')
                z['neutral_gain']+=b['confusion'][1][1]-a['confusion'][1][1]
                z['correct_gain']+=b['correct']-a['correct']
    eligible=[m for m,z in overview.items() if not z['failures'] and z['neutral_gain']>0 and z['correct_gain']>0]
    selected=max(eligible,key=lambda m:(overview[m]['neutral_gain'],overview[m]['correct_gain'],m)) if eligible else 'parent'
    return dict(rule='per-seed every-class and high-overlap retention; positive neutral and overall gain; no test access',
                panels=list(KEYS),selected=selected,comparisons=overview)

