"""Post-repair challenge. Fresh active/passive and irregular action pairs."""
from itertools import product
import panel82
import panel83

PEOPLE = ('glazier locksmith welder','oboeist tenor soprano','fencer wrestler skater',
          'chemist physicist biologist')
VERBS = ('choosing chosen','charging charged','selling sold','telling told',
         'bringing brought','buying bought','rescuing rescued','restraining restrained',
         'pursuing pursued','polishing polished','seeking sought','serving served')


def build():
    rows = []
    for group,i,neg,order in product(PEOPLE,range(len(VERBS)),range(2),range(2)):
        a,b,c = group.split()
        v,w = VERBS[i],VERBS[i^1]
        facts = [(a,b,v),(c,b,w)]
        clauses = [panel82.render((s,o),verb,j^neg,j,('old ',''))[0]
                   for j,(s,o,verb) in enumerate(facts)]
        if order:
            clauses.reverse()
        for hv,hs,(idx,(s,o,verb)) in product(range(2),range(2),enumerate(facts+[(a,b,w)])):
            rows.append(dict(a=' '.join(clauses),b=panel82.render((s,o),verb,hs,hv)[0],
                             label=1 if idx==2 else 2*int((idx^neg)!=hs)))
    return rows
