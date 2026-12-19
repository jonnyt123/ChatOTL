"""Evaluation only. Two distinct events with explicit polarity and open-world reversals."""
from itertools import product
from panel82 import render

PEOPLE = ('archivist curator librarian', 'harpist flutist organist',
          'botanist zoologist ecologist', 'engraver sculptor muralist')
ACTIONS = ('photographing photographed', 'applauding applauded',
           'sketching sketched', 'questioning questioned',
           'following followed', 'saluting saluted',
           'observing observed', 'greeting greeted')


def build():
    rows = []
    for group,i,sign,voice,order in product(PEOPLE,range(len(ACTIONS)),range(2),range(2),range(2)):
        a,b,c = group.split()
        v,w = ACTIONS[i],ACTIONS[i ^ 1]
        clauses = [render((a,b),v,sign,voice)[0],render((c,b),w,1-sign,voice)[0]]
        premise = ' '.join(clauses[::-1] if order else clauses)
        for hv,hs in product(range(2),repeat=2):
            for role,edge,verb,label in (
                    ('first_actor',(a,b),v,2*(hs!=sign)),
                    ('second_actor',(c,b),w,2*(hs==sign)),
                    ('reversed',(b,a),v,1)):
                rows.append(dict(a=premise,b=render(edge,verb,hs,hv)[0],label=label,
                                 role=role,voice=hv,source_voice=voice,positive=hs,order=order))
    return rows
