"""Independent raw-score audit across pinned baselines and new natural identities."""
import hashlib
import json
from pathlib import Path
import sys
from audit93 import checked,compare,F91,F92
from recount91 import require
from recount92 import SIZES as PAST
from gates92 import gates
from calibrate93 import decode

F93='599c3ea87d9f7908b9d518175f420170aacbe161cf3315124402b7fe16c852ab'
SIZES=dict(PAST,f94=1800)
MODES=('frozen','parent','control','context')


def verify_identities(rows,labels):
    require(len(rows)==1800 and len(labels)==1800,'new panel coverage')
    require([r['label'] for r in rows]==list(map(int,labels))==[0,1,2]*600,'labels')
    images,keys,indices=set(),set(),set()
    for i in range(0,len(rows),3):
        block=rows[i:i+3]
        g=block[0]['group'];premise=block[0]['sentence_sha256'][0]
        require(g not in images,'image reuse')
        stage={premise}
        for j,r in enumerate(block):
            require((r['source'],r['split'],r['group'],r['label'])==('snli','train',g,j),'source identity')
            require(r['sentence_sha256'][0]==premise and r['index'] not in indices,'premise/row identity')
            stage.add(r['sentence_sha256'][1]);indices.add(r['index'])
        require(len(stage)==4 and not (stage&keys),'sentence identity')
        images.add(g);keys.update(stage)
    return dict(rows=len(rows),images=len(images),sentences=len(keys))


def gates94(rec):
    old,prior=rec['historical'],{k:v for k,v in rec['f91'].items() if k!='f94'}
    bad=gates(old,prior)
    for label in ('f92','f93'):
        for k in ('f90','f91','f92','action_clauses','challenge_clauses'):
            a,b=[rec[label][k][x] for x in ('parent','calibrated')]
            if b['correct']<a['correct']:bad.append(k+'_'+label+'_correct')
            if b.get('complete',0)<a.get('complete',0):bad.append(k+'_'+label+'_complete')
    a,b=[rec['f93']['f94'][x] for x in ('parent','calibrated')]
    for k in ('correct','complete','hard'):
        if b[k]<a[k]:bad.append('f94_'+k)
    for k in ('false','missed'):
        if b[k]>a[k]:bad.append('f94_'+k)
    if b['correct']<=a['correct']:bad.append('f94_no_gain')
    return bad


def run(folder,old_path,f92_path,f93_path):
    old=checked(old_path,F91)['panels'];middle=checked(f92_path,F92)['panels'];recent=checked(f93_path,F93)['panels']
    data=json.loads((folder/'results.json').read_bytes())
    require(data['training_updates']==2432 and data['positions']==17432576 and
            data['audit_updates']==0 and data['promotion'] is False and
            0<data['arm_cpu_seconds']<3600,'budget')
    require(set(data['panels'])==set(SIZES),'coverage')
    ids=verify_identities(json.loads((folder/'f94-identities.json').read_bytes()),data['panels']['f94']['labels'])
    result={s:{m:dict(historical={},f91={},f92={},f93={}) for m in MODES[2:]} for s in 'ab'}
    hashes={};predictions=0
    for k,n in SIZES.items():
        panel=data['panels'][k];y,h=[list(map(int,panel[m])) for m in ('labels','high')]
        require(len(y)==len(h)==n and set(y)=={0,1,2} and set(h)<={0,1},'labels')
        if k!='f94':require(all(panel[m]==recent[k][m] for m in ('labels','high')),'F93 identities')
        if k not in ('f92','f94'):require(all(panel[m]==old[k][m] for m in ('labels','high')),'F91 identities')
        matched=k in ('matched','fresh_validation','fresh_test','f90','f91','f92','f94')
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
            if k!='f94':
                require(''.join(map(str,pred['parent']))==recent[k]['seeds'][s]['scores']['control']['pred'],'F93 parent replay')
            baselines={'f93':pred['parent']}
            if k!='f94':
                baselines['f92']=list(map(int,recent[k]['seeds'][s]['scores']['parent']['pred']))
                baselines['f91']=list(map(int,middle[k]['seeds'][s]['scores']['parent']['pred'])) if k=='f92' else list(map(int,old[k]['seeds'][s]['scores']['contrast']['pred']))
            if k not in ('f92','f94'):baselines['historical']=list(map(int,old[k]['seeds'][s]['scores']['parent']['pred']))
            for m in MODES[2:]:
                for base,p in baselines.items():
                    result[s][m][base][k]=compare(y,h,p,pred[m],matched)
    for s in 'ab':
        for m in MODES[2:]:
            result[s][m]['failed_checks']=gates94(result[s][m])
    return dict(predictions=predictions,hashes=hashes,identity_inventory=ids,optimizer_updates=0,promotion=False,comparison=result)


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
