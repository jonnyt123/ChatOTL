"""Independent raw-score audit across pinned baselines and new natural identities."""
import hashlib
import json
from pathlib import Path
import sys
from audit93 import checked,compare,F91,F92
from audit94 import verify_identities,gates94,F93
from recount91 import require
from recount92 import SIZES as PAST
from gates92 import gates
from calibrate93 import decode

F94='da207c9537635f53b7b4ed993824495e505c96e4361ab13599773938459dfe3d'
F94_IDS='7e99d277896451fbdee9ea93e43e1f5ba482486436b63889dcc6e19b78c2bf65'
SIZES=dict(PAST,f94=1800,f95=1800)
MODES=('frozen','parent','control','discriminate')


def gates95(rec):
    bad=gates94(rec)
    a,b=[rec['f93']['f95'][x] for x in ('parent','calibrated')]
    for k in ('correct','complete','hard'):
        if b[k]<a[k]:bad.append('f95_'+k)
    for k in ('false','missed'):
        if b[k]>a[k]:bad.append('f95_'+k)
    if b['correct']<=a['correct']:bad.append('f95_no_gain')
    return bad


def cross_exclusion(old,new):
    for key in ('index','group'):
        require(not ({r[key] for r in old}&{r[key] for r in new}),'F94/F95 '+key)
    require(not ({s for r in old for s in r['sentence_sha256']}&
                 {s for r in new for s in r['sentence_sha256']}),'F94/F95 sentence')


def nc_counts(y,p):
    return dict(neutral_to_contradiction=sum(a==1 and b==2 for a,b in zip(y,p,strict=True)),
                contradiction_to_neutral=sum(a==2 and b==1 for a,b in zip(y,p,strict=True)),
                neutral_correct=sum(a==b==1 for a,b in zip(y,p,strict=True)),
                contradiction_correct=sum(a==b==2 for a,b in zip(y,p,strict=True)))


def run(folder,old_path,f92_path,f93_path,f94_path,held_path):
    old=checked(old_path,F91)['panels'];middle=checked(f92_path,F92)['panels'];recent=checked(f93_path,F93)['panels']
    last=checked(f94_path,F94)['panels']
    held=checked(held_path,F94_IDS)
    data=json.loads((folder/'results.json').read_bytes())
    require(data['training_updates']==2432 and data['positions']==17432576 and
            data['audit_updates']==0 and data['promotion'] is False and
            0<data['arm_cpu_seconds']<3600,'budget')
    require(set(data['panels'])==set(SIZES),'coverage')
    old_ids=verify_identities(held,data['panels']['f94']['labels'])
    new=json.loads((folder/'f95-identities.json').read_bytes())
    ids=verify_identities(new,data['panels']['f95']['labels'])
    cross_exclusion(held,new)
    result={s:{m:dict(historical={},f91={},f92={},f93={}) for m in MODES[2:]} for s in 'ab'}
    hashes={};predictions=0; discrimination={}
    for k,n in SIZES.items():
        panel=data['panels'][k];y,h=[list(map(int,panel[m])) for m in ('labels','high')]
        require(len(y)==len(h)==n and set(y)=={0,1,2} and set(h)<={0,1},'labels')
        if k not in ('f94','f95'):require(all(panel[m]==recent[k][m] for m in ('labels','high')),'F93 identities')
        if k not in ('f92','f94','f95'):require(all(panel[m]==old[k][m] for m in ('labels','high')),'F91 identities')
        if k!='f95':require(all(panel[m]==last[k][m] for m in ('labels','high')),'F94 identities')
        matched=k in ('matched','fresh_validation','fresh_test','f90','f91','f92','f94','f95')
        for s in 'ab':
            path=folder/(s+'_'+k+'.b64');raw=path.read_bytes()
            hashes[path.name]=hashlib.sha256(raw).hexdigest()
            z=decode(raw,n)
            pred={}
            for m,values in zip(MODES,z.values(),strict=True):
                p=[max(range(3),key=v.__getitem__) for v in values]
                r=panel['seeds'][s]['scores'][m]
                require(''.join(map(str,p))==r['pred'] and sum(a==b for a,b in zip(y,p))==r['correct'],'score replay')
                pred[m]=p;predictions+=n
            if k not in ('f94','f95'):
                require(''.join(map(str,pred['parent']))==recent[k]['seeds'][s]['scores']['control']['pred'],'F93 parent replay')
            if k!='f95':
                for m in ('frozen','parent'):
                    require(''.join(map(str,pred[m]))==last[k]['seeds'][s]['scores'][m]['pred'],'F94 prediction replay')
            discrimination[s+'_'+k]={m:nc_counts(y,p) for m,p in pred.items()}
            baselines={'f93':pred['parent']}
            if k not in ('f94','f95'):
                baselines['f92']=list(map(int,recent[k]['seeds'][s]['scores']['parent']['pred']))
                baselines['f91']=list(map(int,middle[k]['seeds'][s]['scores']['parent']['pred'])) if k=='f92' else list(map(int,old[k]['seeds'][s]['scores']['contrast']['pred']))
            if k not in ('f92','f94','f95'):baselines['historical']=list(map(int,old[k]['seeds'][s]['scores']['parent']['pred']))
            for m in MODES[2:]:
                for base,p in baselines.items():
                    result[s][m][base][k]=compare(y,h,p,pred[m],matched)
    for s in 'ab':
        for m in MODES[2:]:
            result[s][m]['failed_checks']=gates95(result[s][m])
    return dict(predictions=predictions,hashes=hashes,identity_inventory=ids,excluded_f94_inventory=old_ids,discrimination=discrimination,optimizer_updates=0,promotion=False,comparison=result)


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
