"""Read-only F97 historical identity and teacher replay gate."""
import hashlib,json,sys
from pathlib import Path

F96_RESULTS='b43bc2b0136b428276c3df73f246588b6d721e64063aea714d297cc4aaeb45a5'

def check(old,new):
    if set(old['panels'])!=set(new['panels']):raise ValueError('panel coverage')
    outcomes=0
    for name,panel in old['panels'].items():
        q=new['panels'][name]
        if any(panel[k]!=q[k] for k in ('labels','high')):raise ValueError('F96 panel identity '+name)
        for seed in 'ab':
            for mode in ('frozen','parent'):
                if panel['seeds'][seed]['scores'][mode]['pred']!=q['seeds'][seed]['scores'][mode]['pred']:
                    raise ValueError('F96 baseline replay '+name+'/'+seed+'/'+mode)
                outcomes+=len(panel['labels'])
    return dict(panels=len(old['panels']),baseline_outcomes=outcomes,optimizer_updates=0)

def main(old,new):
    raw=old.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=F96_RESULTS:raise ValueError('F96 scores hash')
    print(json.dumps(check(json.loads(raw),json.loads(new.read_bytes())),sort_keys=True))

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
