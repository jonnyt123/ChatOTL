"""Independently replay every calibrated decision and check retention."""
import json
from pathlib import Path
import sys
import calibrate88 as c
from calibrate88 import require

SIZES = dict(validation=9309,test=8641,matched=900,action=9216,action_clauses=9216,
             challenge=2304,challenge_clauses=2304)


def independent(panel,policy):
    y,h,z = panel
    seeds = policy['seeds']
    weights = policy['weights']
    predictions = []
    for i in range(len(y)):
        total = [0.,0.,0.]
        for seed in seeds:
            for mode,w in zip(('parent','mild','guarded'),weights,strict=True):
                for j,x in enumerate(z[seed][mode][i]):
                    total[j] += w*x
        if h[i]:
            total[0] -= len(seeds)*sum(weights)*policy['offset']/100
        predictions.append(total.index(max(total)))
    require(predictions==c.predict(panel,policy),'decision replay')
    return predictions


def metrics(y,h,p):
    matrix = [[0]*3 for _ in range(3)]
    for a,flag,b in zip(y,h,p,strict=True):
        if flag:
            matrix[a][b]+=1
    result = c.counts(y,h,p)
    require(result['false']==matrix[1][0]+matrix[2][0] and
            result['missed']==sum(matrix[0][1:]) and result['hard']==matrix[1][1]+matrix[2][2],
            'confusion recount')
    result['high_confusion'] = matrix
    return result


def paired(y,p,q):
    fixed = sum(a!=t and b==t for t,a,b in zip(y,p,q,strict=True))
    lost = sum(a==t and b!=t for t,a,b in zip(y,p,q,strict=True))
    return dict(fixed=fixed,lost=lost,delta=fixed-lost)


def failures(records):
    failed = []
    for key,r in records.items():
        old,new = r['parent'],r['calibrated']
        if new['correct']<old['correct']:
            failed.append(key)
        if key in ('validation','test'):
            if new['missed']>=old['missed']:
                failed.append(key+'_missed')
            if new['false']>old['false']:
                failed.append(key+'_false')
            if new['hard']<old['hard']:
                failed.append(key+'_hard')
        if key=='matched' and new['complete']<old['complete']:
            failed.append('complete')
    return failed


def audit(folder,history_path,policy_path,out):
    history = c.history_from(history_path)
    frozen = json.loads(policy_path.read_bytes())
    validation = c.load_panel(folder,history,'validation')
    require(frozen=={s:c.fit(validation,s) for s in c.GROUPS},'policy replay')
    require(set(history['panels'])==set(SIZES),'panels')
    records = {s:{} for s in c.GROUPS}
    for key,size in SIZES.items():
        panel = c.load_panel(folder,history,key)
        y,h,_ = panel
        require(len(y)==size,'coverage')
        if key=='matched':
            require(y==[0,1,2]*300,'triplet order')
        for seeds,entry in frozen.items():
            policies = {m:dict(seeds=seeds,weights=w,offset=0) for m,w in
                        [('parent',[4,0,0]),('mild',[0,4,0]),('guarded',[0,0,4])]}
            policies['calibrated'] = entry['policy']
            pred = {m:independent(panel,p) for m,p in policies.items()}
            row = {m:metrics(y,h,p) for m,p in pred.items()}
            if key=='matched':
                for m,p in pred.items():
                    row[m]['complete'] = sum(p[i:i+3]==[0,1,2] for i in range(0,size,3))
            if key=='validation':
                require(c.counts(y,h,pred['calibrated'])==entry['validation'],'validation totals')
            for m in ('parent','mild','guarded'):
                delta = paired(y,pred[m],pred['calibrated'])
                require(delta['delta']==row['calibrated']['correct']-row[m]['correct'],'paired count')
                row[m]['calibrated_vs_baseline'] = delta
            records[seeds][key] = row
            print('F88_AUDIT',seeds,key,row['calibrated']['correct'],flush=True)
    result = dict(policy_sha256=c.digest(policy_path.read_bytes()),selection=frozen,
                  panels=records,failed_checks={s:failures(r) for s,r in records.items()},
                  historical_predictions=sum(SIZES.values())*8,optimizer_updates=0,promotion=False)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
