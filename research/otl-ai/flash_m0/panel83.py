"""Controlled single-snapshot events. Different verbs denote separate actions.
Only fit() may be used for fitting. All other panels are evaluation only.
"""
from itertools import product
from collections import Counter
import panel82 as prior
import holdout82

TRAIN_PEOPLE = ('abbot friar novice','cobbler weaver dyer','surfer swimmer cyclist',
                'barista server brewer')
TEST_PEOPLE = ('bricklayer roofer builder','cellist drummer guitarist','butler nanny cleaner',
               'climber hiker camper')
TRAIN = ('packing packed','patting patted','shaking shaken','shaving shaved',
         'bending bent','beating beaten','scolding scolded','scanning scanned',
         'poking poked','posting posted','stopping stopped','storing stored',
         'biting bitten','binding bound','switching switched','swapping swapped')
NEW = ('tracing traced','trapping trapped','pinning pinned','pinching pinched',
       'sending sent','seeing seen','striking struck','stroking stroked',
       'punishing punished','punching punched','grabbing grabbed','grading graded',
       'waking woken','wrapping wrapped','throwing thrown','threatening threatened')


def fit():
    out = []
    for people,j,pv,hv,ps,hs in product(TRAIN_PEOPLE,range(len(TRAIN)),*([0,1],)*4):
        a,b,c = people.split()
        verb = TRAIN[j]
        alt = TRAIN[j^1]
        premise = prior.render((a,b),verb,ps,pv)[0]
        for edge,action in (((a,b),verb),((a,b),alt),((a,c),verb),((c,b),verb),((b,a),verb)):
            query = prior.render(edge,action,hs,hv)[0]
            label = 1 if edge!=(a,b) or verb!=action else 2*int(ps!=hs)
            out.append(dict(a=premise,b=query,label=label))
    return out


def fresh():
    rows = []
    for people,j,style,flip,order in product(TEST_PEOPLE,range(len(NEW)),
            ('near','binding','modified'),range(2),range(2)):
        a,b,c = people.split()
        v,w = NEW[j],NEW[j^1]
        facts = [(a,b,v),(b,c,w)]
        query = (a,b,w) if style!='binding' else (c,b,v)
        if style=='binding':
            facts = [(a,b,v),(a,c,w)]
        if style=='modified':
            facts = [(a,b,v),(b,a,w)]
        clauses = [prior.render((s,o),act,i^flip,i,
                   ('local ','quiet ') if style=='modified' else ('',''))[0]
                   for i,(s,o,act) in enumerate(facts)]
        if order:
            clauses.reverse()
        for voice,sign,(i,(s,o,act)) in product(range(2),range(2),enumerate(facts+[query])):
            rows.append(dict(a=' '.join(clauses),b=prior.render((s,o),act,sign,voice)[0],
                             label=1 if i==2 else 2*int((i^flip)!=sign),style=style))
    return rows


def panels():
    return dict(prior.panels(),holdout=holdout82.build(),new=fresh())


def verify():
    historical = set(' '.join(prior.TRAIN+prior.ACTIONS+prior.TEST+prior.NEW+
        prior.old.PEOPLE+prior.old.VERBS+prior.prev.DEV+prior.prev.TEST_VERBS+
        prior.prev.FIT+prior.prev.TRAIN_VERBS+holdout82.PEOPLE+holdout82.VERBS).split())
    train = set(' '.join(TRAIN_PEOPLE+TRAIN).split())
    test = set(' '.join(TEST_PEOPLE+NEW).split())
    if train&test or historical&(train|test):
        raise ValueError('content vocabulary leakage')
    for data,size in ((fit(),5120),(fresh(),9216)):
        if len(data)!=size or len({(r['a'],r['b']) for r in data})!=size:
            raise ValueError('identity')
        if max(len(r[k].encode()) for r in data for k in ('a','b'))>128:
            raise ValueError('width')
    if Counter(r['label'] for r in fresh())!={0:3072,1:3072,2:3072}:
        raise ValueError('balance')
