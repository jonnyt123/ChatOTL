"""Independent scalar replay of the published shared policy across all panels."""
import json
from pathlib import Path
import sys
from audit88 import SIZES,failures,metrics,paired
from calibrate88 import digest,require,winner
from shared89 import VALID,read,search,features,blend,decision
from panel89 import KEYS,split


def identities(new):
    metadata = json.loads((new/'metadata.json').read_bytes())
    seen,images,ids = set(),set(),set()
    for name in KEYS:
        raw = (new/(name+'.json')).read_bytes()
        panel = metadata['panels'][name]
        require(digest(raw)==panel['digest'],'identity digest')
        rows = json.loads(raw)
        require(len(rows)==len(panel['labels']) and panel['labels']=='012'*(len(rows)//3),'labels')
        for i in range(0,len(rows),3):
            block = rows[i:i+3]
            group = block[0]['group']
            require(group not in images and split(group)==name,'image')
            images.add(group)
            premise = block[0]['sentence_sha256'][0]
            keys = {premise}
            for j,r in enumerate(block):
                require((r['label'],r['source'],r['split'],r['group'])==(j,'snli','train',group),'lineage')
                require(r['sentence_sha256'][0]==premise and r['index'] not in ids,'premise or index')
                ids.add(r['index'])
                keys.add(r['sentence_sha256'][1])
            require(len(keys)==4 and not keys&seen,'sentence collision')
            seen.update(keys)
    return dict(groups=len(images),pairs=len(ids),sentence_keys=len(seen))


def replay(panel,seed,policy):
    y,h,scores = panel
    w,limit,offset = (policy[k] for k in ('weights','limit','offset'))
    z = scores[seed]
    pred = []
    for i,flag in enumerate(h):
        p = z['parent'][i]
        gap = abs(p[0]-max(p[1:]))
        if flag and limit is not None and gap>=limit/100:
            pred.append(winner(p))
            continue
        sums = [sum(a*z[mode][i][k] for a,mode in zip(w,('parent','mild','guarded'),strict=True)) for k in range(3)]
        sums[0] -= flag*offset*4/100
        pred.append(winner(sums))
    d = features(panel,seed)
    require(pred==decision(d,blend(d[2],w),limit,offset).tolist(),'decision mismatch')
    return pred


def gates(records):
    failed = failures(records)
    for key in KEYS:
        a,b = records[key]['parent'],records[key]['calibrated']
        for k in ('complete','hard'):
            if b[k]<a[k]:
                failed.append(key+'_'+k)
        if b['missed']>=a['missed']:
            failed.append(key+'_missed')
        if b['false']>a['false']:
            failed.append(key+'_false')
    return failed


def audit(old,new,history,policy_path,out):
    fit = json.loads(policy_path.read_bytes())
    require(fit==search({k:read(old,new,history,k) for k in VALID}),'policy selection')
    inventory = identities(new)
    records = {s:{} for s in 'ab'}
    agreement = {}
    for k in (*SIZES,*KEYS):
        panel = read(old,new,history,k)
        y,h,z = panel
        require(len(y)==SIZES.get(k,4500),'panel size')
        predictions = {}
        for seed in 'ab':
            pred = {m:list(map(winner,z[seed][m])) for m in ('parent','mild','guarded')}
            pred['calibrated'] = replay(panel,seed,fit['policy'])
            predictions[seed] = pred
            row = {m:metrics(y,h,p) for m,p in pred.items()}
            if k in (*KEYS,'matched'):
                for m,p in pred.items():
                    row[m]['complete'] = sum(p[i:i+3]==[0,1,2] for i in range(0,len(y),3))
            row['change'] = paired(y,pred['parent'],pred['calibrated'])
            require(row['change']['delta']==row['calibrated']['correct']-row['parent']['correct'],'paired')
            records[seed][k] = row
        agreement[k] = {m:sum(a==b for a,b in zip(predictions['a'][m],predictions['b'][m],strict=True))
                        for m in predictions['a']}
        print('F89_AUDIT',k,len(y),agreement[k],flush=True)
    result = dict(selection=fit,inventory=inventory,panels=records,agreement=agreement,
                  failed_checks={s:gates(r) for s,r in records.items()},
                  optimizer_updates=0,promotion=False)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
