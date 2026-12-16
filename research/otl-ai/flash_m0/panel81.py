"""Original directed-event fixtures. Labels refer to one snapshot and distinct individuals."""
from itertools import product
from collections import Counter
import panel80

FIT = ('miner diver potter','rider boxer runner','maid host guest','tailor barber smith',
       'pupil tutor dean','warden scout ranger','monk nun priest','queen king prince')
DEV = ('robber thief cop','buyer seller owner','author editor critic','mayor voter citizen')
TRAIN_VERBS = ('pushing pushed','lifting lifted','filming filmed','kicking kicked',
               'pulling pulled','touching touched','painting painted','hugging hugged')
TEST_VERBS = ('chasing chased','feeding fed','carrying carried','holding held',
              'leading led','teaching taught','guiding guided','finding found')


def render(edge, sign, passive, forms, shift=False):
    a,b = edge
    text = panel80.sentence((a,b),sign,'passive' if passive else 'active',forms.split())
    return text.replace(' is ', ' was ') if shift else text


def fit():
    rows = []
    for people,verb,pv,hv,ps,hs in product(FIT,TRAIN_VERBS,*([range(2)]*4)):
        a,b,c = people.split()
        for query in ((a,b),(b,a),(a,c),(c,b)):
            rows.append(dict(a=render((a,b),ps,pv,verb),b=render(query,hs,hv,verb),
                             label=1 if query!=(a,b) else 0 if ps==hs else 2))
    return rows


def fresh():
    rows = []
    for people,verb,style,flip,order in product(DEV,TEST_VERBS,('chain','reciprocal','past'),range(2),range(2)):
        a,b,c = people.split()
        edges = [(a,b),(b,a)] if style=='reciprocal' else [(a,b),(b,c)]
        unknown = (a,c)
        clauses = [render(e,i^flip,i,verb,style=='past') for i,e in enumerate(edges)]
        if order:
            clauses.reverse()
        for hv,hs,(j,query) in product(range(2),range(2),enumerate(edges+[unknown])):
            rows.append(dict(a=' '.join(clauses),b=render(query,hs,hv,verb,style=='past'),
                             label=1 if j==2 else 0 if (j^flip)==hs else 2,style=style))
    return rows


def verify(train,test,legacy):
    pools = []
    for rows,n in ((train,4096),(test,4608),(legacy,8192)):
        if len(rows)!=n or len({(r['a'],r['b']) for r in rows})!=n:
            raise ValueError('panel identity')
        pools.append({s for r in rows for k in ('a','b') for s in r[k].rstrip('.').split('. ')})
        if any(max(len(r[k].encode()) for k in ('a','b'))>128 for r in rows):
            raise ValueError('byte limit')
    if any(pools[i]&pools[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError('sentence leakage')
    for vocab in ((FIT,DEV,panel80.PEOPLE),(TRAIN_VERBS,TEST_VERBS,panel80.VERBS)):
        sets = [set(' '.join(z).split()) for z in vocab]
        if sum(map(len,sets))!=len(set.union(*sets)):
            raise ValueError('vocabulary leakage')
    if Counter(r['label'] for r in test)!={0:1536,1:1536,2:1536}:
        raise ValueError('label balance')


def metrics(rows,pred):
    if len(rows)!=len(pred) or any(type(x) is not int or x not in range(3) for x in pred):
        raise ValueError('predictions')
    m = [[0]*3 for _ in range(3)]
    for r,y in zip(rows,pred,strict=True):
        m[r['label']][y]+=1
    return dict(n=len(rows),correct=sum(m[i][i] for i in range(3)),matrix=m,
                balanced=sum(m[i][i]/sum(m[i]) for i in range(3))/3)
