"""Replay F89 on retained and isolated controls. No policy search or training."""
import json
import re
import sys
from pathlib import Path
from collections import defaultdict
import challenge83
import panel90
from calibrate88 import digest, history_from, load_panel, winner, require
from audit88 import metrics, paired
from verify89 import scalar
from shared89 import features
from consensus89 import vote


def strata(rows, key):
    for i,r in enumerate(rows):
        left,right = [set(re.findall(r"\w+(?:['’]\w+)?",r[k].lower())) for k in 'ab']
        high = int(5*len(left & right)>=4*len(right))
        tags = ['high' if high else 'lower']
        if key=='challenge':
            clauses = r['a'].lower().rstrip('.').split('. ')
            active,passive = sorted(clauses,key=lambda c:'being' in c.split())
            subject = active.split()[2]
            other = passive.split()[-1]
            actor = r['b'].lower().strip('.').split()[-1 if 'being' in right else 1]
            require(actor in (subject,other),'unknown actor')
            passive_event = passive.split('being ')[1].split()[0]
            active_event = active.split(' the ')[0].split()[-1]
            verbs = dict(pair.split() for pair in challenge83.VERBS)
            require(verbs[active_event]!=passive_event,'ambiguous action')
            if other==actor:
                role = 'passive_fact'
            elif {active_event,verbs[active_event]} & right:
                role = 'active_fact'
            else:
                role = 'wrong_actor'
            require(role==('active_fact','passive_fact','wrong_actor')[i%3],'role order')
        else:
            role = r['role']
        tags += [role, 'passive_query' if 'being' in right else 'active_query',
                 'negative_query' if 'not' in right else 'positive_query',
                 'full' if right<=left else 'partial']
        yield high,tags


def compare(panel, tags, seed):
    y,h,z = panel
    peer = 'b' if seed=='a' else 'a'
    x,q = z[seed]['parent'],z[peer]['mild']
    p = list(map(winner,x))
    v = [scalar(a,b,f,30,5) for a,b,f in zip(x,q,h,strict=True)]
    require(v==vote(features(panel,seed),features(panel,peer)[2][1],30,5).tolist(),'vector replay')
    result = dict(parent=metrics(y,h,p),calibrated=metrics(y,h,v),change=paired(y,p,v))
    groups = defaultdict(list)
    for i,labels in enumerate(tags):
        for name in labels:
            groups[name].append(i)
    detail = {}
    for name,ids in groups.items():
        a,b,c = ([seq[i] for i in ids] for seq in (y,p,v))
        detail[name] = dict(n=len(ids),parent=sum(t==u for t,u in zip(a,b)),
                            false_delta=sum((t!=0)*((w==0)-(u==0)) for t,u,w in zip(a,b,c)),
                            **paired(a,b,c))
    if 'high' in groups and ('wrong_actor' in groups or 'reversed' in groups):
        require(all(sorted(y[i:i+3])==[0,1,2] for i in range(0,len(y),3)),'triplet')
        detail['complete_triplets'] = dict(n=len(y)//3,**{
            name:sum(pred[i:i+3]==y[i:i+3] for i in range(0,len(y),3))
            for name,pred in [('parent',p),('calibrated',v)]})
    return result,detail


def check(folder, key, history, rows=None, reference=None):
    panel = load_panel(folder,history,key)
    y,h,_ = panel
    if rows is not None:
        flags,tags = zip(*strata(rows,key))
        require(list(flags)==h and [r['label'] for r in rows]==y,'label or overlap')
    else:
        tags = [['high' if f else 'lower'] for f in h]
    out = {}
    for seed in 'ab':
        report,detail = compare(panel,tags,seed)
        if reference is not None:
            require(report==reference['panels'][seed][key],'F89 recount')
        out[seed] = dict(report=report,groups=detail)
    return out


def run(old,history_path,reference_path,new=None):
    require(digest(reference_path.read_bytes())=='70a16ffb052bd40bbf0a1870f452c9003306e1687ed50ba84842a33f359cb1e1','F89')
    ref = json.loads(reference_path.read_bytes())
    history = history_from(history_path)
    manifest = (old/'SHA256SUMS').read_bytes()
    require(digest(manifest)=='3af54c997493bb36d35de28917d9eaa06df5a2c58f4efe79eb31af03afd1a703','archive')
    for line in manifest.decode().splitlines():
        sha,name = line.split()
        if name.endswith(('_test.b64','_challenge.b64')):
            require(digest((old/name).read_bytes())==sha,'scores')
    result = dict(optimizer_updates=0,promotion=False)
    result['challenge'] = check(old,'challenge',history,challenge83.build(),ref)
    result['test'] = check(old,'test',history,None,ref)
    if new:
        metadata = json.loads((new/'metadata.json').read_bytes())
        rows = panel90.build()
        raw = json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
        require(metadata['training_hashes']==history['training_hashes'] and
                metadata['panels']['control']['digest']==digest(raw),'control identity')
        result['control'] = check(new,'control',metadata,rows)
    return result


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
