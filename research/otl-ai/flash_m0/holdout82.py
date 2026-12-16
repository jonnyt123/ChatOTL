"""Post-fit checks on unseen actors and actions. Distinct people per scene."""
from itertools import product
import panel82 as p

PEOPLE = ('butcher grocer vendor','professor lecturer scholar','referee gymnast athlete',
          'rancher cowboy jockey')
VERBS = ('tapping tapped','tagging tagged','praising praised','protecting protected',
         'hurting hurt','humoring humored','blaming blamed','blocking blocked')


def build():
    rows = []
    for people,j,mode,flip,order in product(PEOPLE,range(8),('actor','recipient','similar'),range(2),range(2)):
        a,b,c = people.split()
        v,w = VERBS[j],VERBS[j^1]
        if mode=='similar':
            events = [(a,b,v),(b,c,v),(a,b,w)]
        elif mode=='actor':
            events = [(a,b,v),(b,a,v),(a,c,v)]
        else:
            events = [(b,a,v),(a,b,v),(c,b,v)]
        clauses = [p.render((s,o),verb,i^flip,i,('new ','older '))[0]
                   for i,(s,o,verb) in enumerate(events[:2])]
        if order:
            clauses.reverse()
        for hv,hs,(i,(s,o,verb)) in product(range(2),range(2),enumerate(events)):
            rows.append(dict(a=' '.join(clauses),b=p.render((s,o),verb,hs,hv)[0],
                             label=1 if i==2 else 0 if (i^flip)==hs else 2,style=mode))
    return rows
