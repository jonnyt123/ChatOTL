"""Authenticate policy fitting inputs and independently evaluate every decision."""
import hashlib
import json
from pathlib import Path
import sys
from calibrate93 import fit,decode,MODES,KEYS
from recount91 import count,require
from recount92 import SIZES
from gates92 import gates

F91='ca8f7681bef9b0abe75595a6fa55e1677285f7e356b1189e2292cdd4f4b37d46'
F92='adbd1866e5c447014162acdf36d54ee9429104452c55abb362b356c0ed54b9a4'


def checked(path,sha):
    raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==sha,'prior archive')
    return json.loads(raw)


def extract_baselines(old,new,out):
    a,b=checked(old,F91),checked(new,F92)
    raw={name:{k:d['panels'][k] for k in KEYS} for name,d in [('f91',a),('f92',b)]}
    out.write_text(json.dumps(raw,sort_keys=True,separators=(',',':')))


def decision(z,flag,offset):
    # Independently compare pairwise differences to the requested logit offset.
    a,b,c=z
    rival=1 if b>=c else 2
    return 0 if a+flag*offset/100>=z[rival] else rival


def compare(y,h,a,b,matched):
    fixed=sum(t!=p and t==q for t,p,q in zip(y,a,b,strict=True))
    lost=sum(t==p and t!=q for t,p,q in zip(y,a,b,strict=True))
    return dict(parent=count(y,h,a,matched),calibrated=count(y,h,b,matched),
                change=dict(fixed=fixed,lost=lost,delta=fixed-lost))


def run(folder,validation,old_path,new_path):
    data=json.loads((folder/'results.json').read_bytes())
    old=checked(old_path,F91)['panels']
    new=checked(new_path,F92)['panels']
    require(data['training_updates']==2432 and data['positions']==17432576 and
            data['audit_updates']==0 and data['promotion'] is False and
            0<data['arm_cpu_seconds']<3600,'budget')
    require(set(data['panels'])==set(SIZES),'coverage')
    policy=json.loads((folder/'policy.json').read_bytes())
    require(policy==fit(validation),'policy replay')
    require(json.loads((validation/'validation.json').read_bytes())=={k:data['panels'][k] for k in KEYS},'validation records')
    result={s:{m:{v:dict(historical={},f91={},f92={}) for v in ('raw','calibrated')}
                for m in MODES[2:]} for s in 'ab'}
    hashes={}
    predictions=0
    for k,n in SIZES.items():
        panel=data['panels'][k]
        y,h=[list(map(int,panel[m])) for m in ('labels','high')]
        require(len(y)==len(h)==n and set(y)=={0,1,2} and set(h)<={0,1},'labels')
        require(all(panel[m]==new[k][m] for m in ('labels','high')),'F92 identities')
        if k!='f92':require(all(panel[m]==old[k][m] for m in ('labels','high')),'F91 identities')
        matched=k in ('matched','fresh_validation','fresh_test','f90','f91','f92')
        for s in 'ab':
            path=folder/(s+'_'+k+'.b64')
            raw=path.read_bytes()
            hashes[path.name]=hashlib.sha256(raw).hexdigest()
            if k in KEYS:require(raw==(validation/path.name).read_bytes(),'validation bytes')
            scores=decode(raw,n)
            pred={}
            for m in MODES:
                p=[decision(z,f,0) for z,f in zip(scores[m],h,strict=True)]
                r=panel['seeds'][s]['scores'][m]
                require(''.join(map(str,p))==r['pred'] and sum(t==v for t,v in zip(y,p))==r['correct'],'raw identity')
                pred[m]=p
                predictions+=n
            require(''.join(map(str,pred['parent']))==new[k]['seeds'][s]['scores']['clause']['pred'],'F92 replay')
            for m in MODES[2:]:
                offset=policy['modes'][m]['offset']
                p=[decision(z,f,offset) for z,f in zip(scores[m],h,strict=True)]
                predictions+=n
                f91=list(map(int,new[k]['seeds'][s]['scores']['parent']['pred'])) if k=='f92' else list(map(int,old[k]['seeds'][s]['scores']['contrast']['pred']))
                for variant,b in [('raw',pred[m]),('calibrated',p)]:
                    rec=result[s][m][variant]
                    rec['f92'][k]=compare(y,h,pred['parent'],b,matched)
                    rec['f91'][k]=compare(y,h,f91,b,matched)
                    if k!='f92':
                        f86=list(map(int,old[k]['seeds'][s]['scores']['parent']['pred']))
                        rec['historical'][k]=compare(y,h,f86,b,matched)
    for s in 'ab':
        for m in MODES[2:]:
            for variant,rec in result[s][m].items():
                bad=gates(rec['historical'],rec['f91'])
                for k in ('f90','f91','f92','action_clauses','challenge_clauses'):
                    a,b=[rec['f92'][k][v] for v in ('parent','calibrated')]
                    if b['correct']<a['correct']:bad.append(k+'_F92_correct')
                    if b.get('complete',0)<a.get('complete',0):bad.append(k+'_F92_complete')
                if variant=='calibrated' and not policy['modes'][m]['qualified']:bad.append('validation_policy_unqualified')
                rec['failed_checks']=bad
    return dict(predictions=predictions,hashes=hashes,optimizer_updates=0,promotion=False,
                policy=policy,comparison=result)


if __name__=='__main__':
    args=sys.argv[1:]
    if args[0]=='baselines':extract_baselines(*map(Path,args[1:]))
    else:print(json.dumps(run(*map(Path,args)),sort_keys=True,indent=2))
