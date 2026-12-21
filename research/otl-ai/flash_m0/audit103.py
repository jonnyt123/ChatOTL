"""Independent raw-score audit across pinned baselines and new natural identities."""
import hashlib
import struct
import json
from pathlib import Path
import sys
from audit93 import checked,compare,F91,F92
from audit94 import verify_identities,F93
from audit95 import gates95,cross_exclusion,nc_counts,F94,F94_IDS
from select103 import choose,KEYS
from recount91 import require
from recount92 import SIZES as PAST
from gates92 import gates
from calibrate93 import decode

F95='3b871f55979c08dbfa240ff0efcb9bd2bf84a44d728ddfe22d6f2e4d9889b0c6'
F95_IDS='b166ee9ddecb89f71a2a86bc93247eda74043b64d8f21a102587c0258c4a2ba4'
F101_RESULTS='f13a92193045d4c2274e2c5ddfdae7beeb7770eab7dcd4ddc92c8b5a1f1cebe0'
F102_RESULTS='780f06c8bbc9425e80aeda2ceecfb589e0a967d746e41d782b491ac77f75caf8'
F102_IDS='eefaec33eb8316af7abd881a257eee6ee4b1a4f1f18f9fd3bebf1408ac111571'
SIZES=dict(PAST,f94=1800,f95=1800,f96=1800,mnli_validation=360,mnli_test=240,f98_validation=900,f98_test=900,f99_validation=900,f99_test=900,f100_validation=900,f100_test=900,f101_validation=900,f101_test=900,f102_validation=900,f102_test=900,f103_validation=900,f103_test=900)
MODES=('frozen','parent','control','neutral')
OLD_NEW=('f94','f95','f96','mnli_validation','mnli_test','f98_validation','f98_test','f99_validation','f99_test','f100_validation','f100_test','f101_validation','f101_test','f102_validation','f102_test','f103_validation','f103_test')
NEW=('f96','mnli_validation','mnli_test','f98_validation','f98_test','f99_validation','f99_test','f100_validation','f100_test','f101_validation','f101_test','f102_validation','f102_test','f103_validation','f103_test')


def gates96(rec):
    bad=gates95(rec)
    for name in NEW:
        a,b=[rec['f93'][name][x] for x in ('parent','calibrated')]
        for k in ('correct','hard'):
            if b[k]<a[k]:bad.append(name+'_'+k)
        for k in ('false','missed'):
            if b[k]>a[k]:bad.append(name+'_'+k)
        for y in (1,2):
            if b['confusion'][y][y]<a['confusion'][y][y]:bad.append(name+'_class'+str(y))
        if name in ('f96','f98_validation','f98_test','f99_validation','f99_test','f100_validation','f100_test','f101_validation','f101_test','f102_validation','f102_test','f103_validation','f103_test'):
            if b['complete']<a['complete']:bad.append(name+'_complete')
            if b['correct']<=a['correct']:bad.append(name+'_no_gain')
    return bad


def identity_check(train,held94,held95,held96,mnli,data):
    from collections import Counter
    cross_exclusion(held94,held95);cross_exclusion(held94,held96);cross_exclusion(held95,held96)
    seen={s for r in held94+held95+held96 for s in r['sentence_sha256']}
    used={s for r in train for s in r['sentence_sha256']}
    require(len(train)==1800 and len(used)==3600 and not seen&used,'MNLI training isolation')
    require(Counter((r['genre'],r['label']) for r in train)=={(g,y):200 for g in ('government','travel','slate') for y in range(3)},'training genre/class balance')
    trainkeys={(r['source'],r['split'],r['index']) for r in train};groups={r['group'] for r in train}
    require(len(trainkeys)==len(groups)==1800 and all((r['source'],r['split'])==('mnli','train') for r in train),'MNLI fitting identities')
    for name,genres,split in [('mnli_validation',('government','travel','slate'),'validation_matched'),('mnli_test',('verbatim','oup'),'validation_mismatched')]:
        rs=mnli[name]
        require(len(rs)==SIZES[name] and [r['label'] for r in rs]==list(map(int,data['panels'][name]['labels'])),'MNLI labels')
        require(Counter((r['genre'],r['label']) for r in rs)=={(g,y):40 for g in genres for y in range(3)},'MNLI panel balance')
        require(all((r['source'],r['split'])==('mnli',split) for r in rs),'MNLI official dev partition')
        k={s for r in rs for s in r['sentence_sha256']};g={r['group'] for r in rs}
        require(len(k)==2*len(rs) and len(g)==len(rs) and not k&(used|seen) and not g&groups,'MNLI disjoint')
        seen.update(k);groups.update(g)
    return dict(train_rows=len(train),mnli_validation=len(mnli['mnli_validation']),mnli_test=len(mnli['mnli_test']))


def run(folder,old_path,f92_path,f93_path,f95_path,held94,held95,held101,f101_path,held102,f102_path,manifest_path):
    old=checked(old_path,F91)['panels'];middle=checked(f92_path,F92)['panels'];recent=checked(f93_path,F93)['panels']
    last=checked(f95_path,F95)['panels']
    history101=checked(f101_path,F101_RESULTS)['panels']
    history102=checked(f102_path,F102_RESULTS)['panels']
    require(hashlib.sha256(Path(held102).read_bytes()).hexdigest()==F102_IDS,'F102 identity digest')
    require(Path(held102).read_bytes()==(folder/'f102-identities.json').read_bytes(),'F102 identity replay')
    a94=checked(held94,F94_IDS);a95=checked(held95,F95_IDS)
    data=json.loads((folder/'results.json').read_bytes())
    require(data['training_updates']==2432 and data['positions']==17432576 and
            data['audit_updates']==0 and data['promotion'] is False and
            0<data['arm_cpu_seconds']<3600,'budget')
    require(set(data['panels'])==set(SIZES),'coverage')
    old_ids=verify_identities(a94,data['panels']['f94']['labels'])
    ids95=verify_identities(a95,data['panels']['f95']['labels'])
    new=json.loads((folder/'f96-identities.json').read_bytes())
    ids=verify_identities(new,data['panels']['f96']['labels'])
    manifest=json.loads(manifest_path.read_bytes())
    external=identity_check(manifest['mnli_inventory'],a94,a95,new,json.loads((folder/'mnli-identities.json').read_bytes()),data)
    all_held=a94+a95+new+[r for rs in json.loads((folder/'mnli-identities.json').read_bytes()).values() for r in rs]+manifest['mnli_inventory']
    seen={x for r in all_held for x in r['sentence_sha256']}
    groups={(r['source'],r['group']) for r in all_held}
    indices={(r['source'],r['split'],r['index']) for r in all_held}
    fresh_ids={}
    require(manifest['learning_rate']==manifest['effective_learning_rate'] and manifest['effective_learning_rate']==0.0012,'manifest effective learning rate')
    require(manifest['flip_thresholds']=={'control':0.0,'neutral':0.0} and manifest['negative_weights']==[1.0,2.0],'F103 objective calibration')
    require(manifest['initial_bias']=={'control':-1.0,'neutral':-1.0} and manifest['objectives']==['prevalence_aware_cost_sensitive_pair_flip_log_loss'],'F103 objective identity')
    for stage,expected in [(98,manifest['excluded_f98']),(99,manifest['excluded_f99']),(100,manifest['excluded_f100']),(101,manifest['excluded_f101']),(102,manifest['excluded_f102']),(103,manifest['fresh_holdout_sha256'])]:
        raw=(folder/f'f{stage}-identities.json').read_bytes()
        require(hashlib.sha256(raw).hexdigest()==expected,'holdout manifest hash')
        part=json.loads(raw)
        keys=(f'f{stage}_validation',f'f{stage}_test')
        require(set(part)==set(keys),'fresh partitions')
        for k in keys:
            rs=part[k]
            sentence={x for r in rs for x in r['sentence_sha256']}
            group={(r['source'],r['group']) for r in rs}
            index={(r['source'],r['split'],r['index']) for r in rs}
            require(len(rs)==len(index)==900 and len(group)==300 and len(sentence)==1200,'fresh inventory')
            require(not (sentence&seen or group&groups or index&indices),'fresh identity intersection')
            require([r['label'] for r in rs]==list(map(int,data['panels'][k]['labels']))==[0,1,2]*300,'fresh labels')
            seen.update(sentence);groups.update(group);indices.update(index)
        fresh_ids.update(part)
    result={s:{m:dict(historical={},f91={},f92={},f93={}) for m in MODES[2:]} for s in 'ab'}
    hashes={};predictions=0; discrimination={};guard={};flip_evidence={}
    for k,n in SIZES.items():
        panel=data['panels'][k];y,h=[list(map(int,panel[m])) for m in ('labels','high')]
        require(len(y)==len(h)==n and set(y)=={0,1,2} and set(h)<={0,1},'labels')
        if k in history101:
            require(all(panel[m]==history101[k][m] for m in ('labels','high')),'F101 historical identities')
        if k in history101:
            for s in 'ab':
                require(panel['seeds'][s]['scores']['parent']['pred']==history101[k]['seeds'][s]['scores']['parent']['pred'],'F101 parent prediction identity')
        if k in history102:
            require(all(panel[m]==history102[k][m] for m in ('labels','high')),'F102 historical identities')
            for s in 'ab':
                require(panel['seeds'][s]['scores']['parent']['pred']==history102[k]['seeds'][s]['scores']['parent']['pred'],'F102 parent prediction identity')
        if k not in OLD_NEW:require(all(panel[m]==recent[k][m] for m in ('labels','high')),'F93 identities')
        if k not in ('f92',*OLD_NEW):require(all(panel[m]==old[k][m] for m in ('labels','high')),'F91 identities')
        if k not in NEW:require(all(panel[m]==last[k][m] for m in ('labels','high')),'F94 identities')
        matched=k in ('matched','fresh_validation','fresh_test','f90','f91','f92','f94','f95','f96','f98_validation','f98_test','f99_validation','f99_test','f100_validation','f100_test','f101_validation','f101_test','f102_validation','f102_test','f103_validation','f103_test')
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
            direct=panel['seeds'][s]['guard']['direct']
            combined={m:sum((x==0)!=(y==0) for x,y in zip(pred['parent'],pred[m],strict=True)) for m in MODES[2:]}
            if k.endswith('_clauses'):
                rawpath=folder/(s+'_'+k+'_direct.b64')
                rawdirect=rawpath.read_bytes()
                hashes[rawpath.name]=hashlib.sha256(rawdirect).hexdigest()
                upstream=list(decode(rawdirect,2*n).values())
                prepred=[[max(range(3),key=v.__getitem__) for v in mode] for mode in upstream]
                require(direct=={m:sum((x==0)!=(y==0) for x,y in zip(prepred[1],prepred[i],strict=True)) for i,m in enumerate(MODES[2:],2)},'raw direct guard recount')
                def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
                for original,pooled in zip(upstream,z.values(),strict=True):
                    replay=[tuple(max(f32(original[2*j][i]-original[2*j][1]),f32(original[2*j+1][i]-original[2*j+1][1])) for i in range(3)) for j in range(n)]
                    require(replay==pooled,'raw legacy pooling replay')
            require(direct==dict(control=0,neutral=0),'direct entailment invariant')
            require(combined==panel['seeds'][s]['guard']['combined'],'combined guard recount')
            if not k.endswith('_clauses'):require(not any(combined.values()),'full-text entailment invariant')
            guard[s+'_'+k]=combined
            if k not in OLD_NEW:
                require(''.join(map(str,pred['parent']))==recent[k]['seeds'][s]['scores']['control']['pred'],'F93 parent replay')
            if k not in NEW:
                for m in ('frozen','parent'):
                    require(''.join(map(str,pred[m]))==last[k]['seeds'][s]['scores'][m]['pred'],'F94 prediction replay')
            discrimination[s+'_'+k]={m:nc_counts(y,p) for m,p in pred.items()}
            flip_evidence[s+'_'+k]={}
            for m in MODES[2:]:
                entries={}
                for origin,dest in ((1,2),(2,1)):
                    labels=[truth for truth,before,after in zip(y,pred['parent'],pred[m],strict=True) if before==origin and after==dest]
                    entries[f'{origin}_to_{dest}']=dict(total=len(labels),helpful=labels.count(dest),harmful=labels.count(origin),entailment_truth=labels.count(0))
                flip_evidence[s+'_'+k][m]=entries

            baselines={'f93':pred['parent']}
            if k not in OLD_NEW:
                baselines['f92']=list(map(int,recent[k]['seeds'][s]['scores']['parent']['pred']))
                baselines['f91']=list(map(int,middle[k]['seeds'][s]['scores']['parent']['pred'])) if k=='f92' else list(map(int,old[k]['seeds'][s]['scores']['contrast']['pred']))
            if k not in ('f92',*OLD_NEW):baselines['historical']=list(map(int,old[k]['seeds'][s]['scores']['parent']['pred']))
            for m in MODES[2:]:
                for base,p in baselines.items():
                    result[s][m][base][k]=compare(y,h,p,pred[m],matched)
    for s in 'ab':
        for m in MODES[2:]:
            result[s][m]['failed_checks']=gates96(result[s][m])+[k+'_entailment_invariant' for k in SIZES if guard[s+'_'+k][m]]
    selection=choose({k:data['panels'][k] for k in KEYS})
    require(selection==json.loads((folder/'selection.json').read_bytes()),'validation selection replay')
    return dict(flip_evidence=flip_evidence,guard=guard,fresh_inventory={k:len(v) for k,v in fresh_ids.items()},selection=selection,external_inventory=external,predictions=predictions,hashes=hashes,identity_inventory=ids,excluded_f94_inventory=old_ids,excluded_f95_inventory=ids95,excluded_f102_identity_sha256=F102_IDS,discrimination=discrimination,optimizer_updates=0,promotion=False,comparison=result)


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))

