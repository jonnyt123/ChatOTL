"""Balanced directed-event groups. Test identities and vocabulary stay outside fitting."""
from itertools import product
from panel82 import render

FIT = ('beekeeper forester ranger', 'bookbinder typesetter printer',
       'plasterer tiler roofer', 'caddie referee umpire',
       'conductor chorister violinist', 'barrister solicitor notary',
       'astronaut technician mechanic', 'podiatrist dentist pharmacist')
FIT_VERBS = ('examining examined','accompanying accompanied','comforting comforted',
             'assisting assisted','consulting consulted','congratulating congratulated',
             'instructing instructed','directing directed','noticing noticed','monitoring monitored')
# Heldout occupations and predicates are separate from both fitting and F90.
TEST = ('cartographer surveyor navigator','embalmer florist gardener',
        'accordionist trombonist bassist','geologist seismologist mineralogist')
TEST_VERBS = ('approaching approached','addressing addressed','inspecting inspected',
              'praising praised','criticizing criticized','challenging challenged')


def groups(split):
    people,verbs = (FIT,FIT_VERBS) if split=='fit' else (TEST,TEST_VERBS)
    if split not in ('fit','test'):
        raise ValueError('split')
    out = []
    for roles,i,pv,hv,order in product(people,range(len(verbs)),range(2),range(2),range(2)):
        a,b,c = roles.split()
        v,w = verbs[i],verbs[i^1]
        block = []
        for sign in range(2):
            query = render((a,b),v,sign,hv)[0]
            other = render((c,b),w,1,pv)[0]
            for label,edge,polarity in ((0,(a,b),sign),(1,(b,a),sign),(2,(a,b),1-sign)):
                fact = render(edge,v,polarity,pv)[0]
                premise = ' '.join((other,fact) if order else (fact,other))
                block.append(dict(a=premise,b=query,label=label))
        out.append(block)
    return out


def rows(split):
    return [r for group in groups(split) for r in group]
