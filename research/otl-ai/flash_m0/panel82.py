"""New synthetic events. A role is unique within a scene, adjectives add detail.
Each action is a separate predicate. Unspecified facts are open-world.
"""
from itertools import product
from collections import Counter
import panel80 as old
import panel81 as prev
import stress81

TRAIN = ('agent guide leader','sheriff deputy marshal','waiter manager boss',
         'visitor resident captain','mason helper plumber','player trainer mentor')
TEST = ('gardener florist groom','cashier porter patron','surgeon intern patient','musician scoutmaster courier')
ACTIONS = ('washing washed','moving moved','dragging dragged','checking checked',
           'inviting invited','warning warned','paying paid','showing shown',
           'picking picked','meeting met','interviewing interviewed','escorting escorted')
NEW = ('tracking tracked','training trained','hiring hired','hitting hit',
       'drawing drawn','driving driven','catching caught','carving carved')


def render(edge,forms,sign,passive,mods=('',''),tense='is',prefix=''):
    a,b = edge
    ing,part = forms.split()
    s,o = (b,a) if passive else (a,b)
    verb = 'being '+part+' by' if passive else ing
    aux = tense if sign else tense+' not'
    text = f'{prefix}the {mods[0]}{s} {aux} {verb} the {mods[1]}{o}.'
    text = text[0].upper()+text[1:]
    tokens = text.lower()[:-1].split()
    labels = [1 if t==a else 2 if t==b else 3 if t in (ing,part) else
              4 if t=='not' else 0 for t in tokens]
    return text,labels


def fit():
    rows,annotations = [],{}
    for i,j,pv,hv,ps,hs in product(range(len(TRAIN)),range(len(ACTIONS)),*([0,1],)*4):
        a,b,c = TRAIN[i].split()
        verb = ACTIONS[j]
        alt = ACTIONS[(j+1)%len(ACTIONS)]
        for k,(x,y,v) in enumerate(((a,b,verb),(a,b,alt),(b,a,verb),(a,c,verb))):
            mode = (i+j+k+pv+2*hv+ps+hs)%4
            mods = (('tall ','busy ','kind ')[j%3] if mode&1 else '', ('calm ','nice ','polite ')[i%3] if mode&2 else '')
            u,ut = render((a,b),verb,ps,pv,mods,'is' if i%2 else 'was')
            w,wt = render((x,y),v,hs,hv,tense='is' if i%2 else 'was')
            annotations[u],annotations[w] = ut,wt
            rows.append(dict(a=u,b=w,label=1 if k else 0 if ps==hs else 2))
    return rows,annotations


def fresh():
    rows = []
    for people,j,style,flip,order in product(TEST,range(8),('action','binding','fronted'),range(2),range(2)):
        a,b,c = people.split()
        v,w,z = [NEW[(j+k)%len(NEW)] for k in range(3)]
        events = [(a,b,v),(a,b,w),(a,b,z)] if style=='action' else [(a,b,v),(b,c,w),(a,b,w)]
        clauses = []
        for i,(s,o,verb) in enumerate(events[:2]):
            mods = ('quiet ','') if i else ('','older ')
            prefix = 'today, ' if style=='fronted' else ''
            clauses.append(render((s,o),verb,i^flip,i,mods,prefix=prefix)[0])
        if order:
            clauses.reverse()
        for voice,sign,(idx,(s,o,verb)) in product(range(2),range(2),enumerate(events)):
            q = render((s,o),verb,sign,voice)[0]
            rows.append(dict(a=' '.join(clauses),b=q,style=style,
                             label=1 if idx==2 else 0 if (idx^flip)==sign else 2))
    return rows


def panels():
    stress = stress81.build()
    return dict(f80=old.build(),f81=prev.fresh(),predicate=[r for r in stress if r['style']=='predicate'],
                modifier=[r for r in stress if r['style']=='modifier'],fresh=fresh())


def check(rows,tests):
    def sentences(rs):
        return {s for r in rs for k in ('a','b') for s in r[k][:-1].split('. ')}
    train = sentences(rows)
    if len(rows)!=4608 or len({(r['a'],r['b']) for r in rows})!=4608:
        raise ValueError('fit identity')
    for name,data in tests.items():
        if train & sentences(data):
            raise ValueError('overlap')
        if len({(r['a'],r['b']) for r in data})!=len(data):
            raise ValueError('duplicate')
        if max(len(r['a'].encode()) for r in data)>128:
            raise ValueError('input width')
    if Counter(r['label'] for r in tests['fresh'])!={0:1536,1:1536,2:1536}:
        raise ValueError('balance')
    a = set(' '.join(TRAIN+ACTIONS).split())
    b = set(' '.join(TEST+NEW+old.PEOPLE+old.VERBS+prev.DEV+prev.TEST_VERBS).split())
    if a&b:
        raise ValueError('content vocabulary')
