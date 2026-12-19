"""Held-out coordinated event descriptions, independent of the F91 renderer."""
from itertools import product

PEOPLE = ('Nell Oren Pax','Rhea Sven Tilda','Uma Vito Wynn','Xena Yusef Zora',
          'Inez Joss Kato','Leda Miro Niko')
VERBS = ('alert alerting alerted','admire admiring admired','photograph photographing photographed',
         'assist assisting assisted','welcome welcoming welcomed','thank thanking thanked',
         'question questioning questioned','visit visiting visited')


def clause(actor,recipient,verb,positive,passive,tense):
    _,ing,part=verb.split()
    aux='was' if tense else 'is'
    neg='' if positive else ' not'
    if passive:
        return f'{recipient} {aux}{neg} being {part} by {actor}'
    return f'{actor} {aux}{neg} {ing} {recipient}'


def build():
    rows=[]
    for trio,i,pv,hv,order,sign in product(PEOPLE,range(len(VERBS)),range(2),range(2),range(2),range(2)):
        a,b,c=trio.split()
        verb,other=VERBS[i],VERBS[i^1]
        tense=i%2
        query=clause(a,b,verb,sign,hv,tense)+'.'
        distractor=clause(b,c,other,1-sign,1-pv,tense)
        for label,edge,polarity in ((0,(a,b),sign),(1,(b,a),sign),(2,(a,b),1-sign)):
            event=clause(*edge,verb,polarity,pv,tense)
            premise=f'While {distractor}, {event}.' if order else f'{event}, while {distractor}.'
            rows.append(dict(a=premise,b=query,label=label))
    return rows
