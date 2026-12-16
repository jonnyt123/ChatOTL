"""Post-fit falsification tests. No parameter selection or training."""
from itertools import product
import panel81 as p


def build():
    rows = []
    for group,j,style,flip,order in product(p.DEV,range(8),('predicate','modifier'),range(2),range(2)):
        a,b,c = group.split()
        verbs = [p.TEST_VERBS[(j+i)%8] for i in range(3)]
        if style=='predicate':
            events = [((a,b),v) for v in verbs]
        else:
            events = [((a,b),verbs[0]),((b,c),verbs[0]),((a,c),verbs[0])]
        clauses = [p.render(e,i^flip,i,v) for i,(e,v) in enumerate(events[:2])]
        if style=='modifier':
            clauses = [s.replace('The ','The young ').replace(' the ',' the young ') for s in clauses]
        if order:
            clauses.reverse()
        for hv,hs,(i,(edge,v)) in product(range(2),range(2),enumerate(events)):
            rows.append(dict(a=' '.join(clauses),b=p.render(edge,hs,hv,v),
                             label=1 if i==2 else 0 if (i^flip)==hs else 2,style=style))
    return rows
