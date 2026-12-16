"""Original evaluation-only controlled English. Distinct people, one snapshot.
Each premise specifies two directed facts. The reverse edges are unknown.
No hypothesis alone or unordered premise bag identifies the correct label.
"""
from itertools import product
from collections import Counter, defaultdict
import hashlib
import json

PEOPLE = ('doctor nurse pilot', 'driver teacher farmer', 'cook dancer painter',
          'singer judge actor', 'guard baker sailor', 'writer chef poet',
          'artist student coach', 'clerk lawyer dentist')
VERBS = ('helping helped', 'watching watched', 'following followed',
         'calling called', 'thanking thanked', 'photographing photographed',
         'greeting greeted', 'visiting visited')


def sentence(edge, positive, voice, forms):
    a,b = edge
    aux = 'is' if positive else 'is not'
    if voice == 'active':
        return f'The {a} {aux} {forms[0]} the {b}.'
    return f'The {b} {aux} being {forms[1]} by the {a}.'


def build():
    rows = []
    for people,verb,inward,flip,order in product(PEOPLE,VERBS,range(2),range(2),range(2)):
        a,b,c = people.split()
        forms = verb.split()
        edges = [(a,b),(a,c)] if not inward else [(b,a),(c,a)]
        facts = {edge: bool(j ^ flip) for j,edge in enumerate(edges)}
        clauses = [sentence(e, facts[e], 'active', forms) for e in edges]
        if order:
            clauses.reverse()
        for voice,edge in product(('active','passive'), edges):
            for reverse,positive in product(range(2), (False,True)):
                query = edge[::-1] if reverse else edge
                label = 1 if query not in facts else 0 if facts[query] == positive else 2
                rows.append(dict(a=' '.join(clauses), b=sentence(query,positive,voice,forms),
                                 voice=voice, positive=positive, label=label, order=order))
    validate(rows)
    return rows


def validate(rows):
    if len(rows) != 8192 or len({(r['a'],r['b']) for r in rows}) != len(rows):
        raise ValueError('panel identity')
    controls = defaultdict(Counter)
    for r in rows:
        if max(len(r[k].encode()) for k in ('a','b')) > 128:
            raise ValueError('byte bounds')
        bag = tuple(sorted(r['a'].lower().replace('.','').split()))
        controls[bag,r['b']][r['label']] += 1
    if len(controls) != 1024 or any(x != {0:2,1:4,2:2} for x in controls.values()):
        raise ValueError('matched lexical controls')


def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def metrics(rows, pred):
    if len(pred) != len(rows) or any(type(x) is not int or x not in range(3) for x in pred):
        raise ValueError('prediction coverage')
    table = [[0]*3 for _ in range(3)]
    groups = defaultdict(list)
    order = defaultdict(list)
    for r,y in zip(rows,pred,strict=True):
        table[r['label']][y] += 1
        groups[r['a'],r['voice']].append(y == r['label'])
        order[tuple(sorted(r['a'][:-1].split('. '))),r['b']].append(y)
    if any(len(g)!=8 for g in groups.values()) or any(len(g)!=2 for g in order.values()):
        raise ValueError('incomplete controls')
    return dict(confusion=table, correct=sum(table[i][i] for i in range(3)),
                balanced_accuracy=sum(table[i][i]/sum(table[i]) for i in range(3))/3,
                complete_groups=sum(map(all,groups.values())), groups=len(groups),
                order_flips=sum(a!=b for a,b in order.values()), order_pairs=len(order))
