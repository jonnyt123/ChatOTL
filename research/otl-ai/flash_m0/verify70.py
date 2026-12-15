"""Independent inference-only audit. No optimizer steps or release authority."""
import collections
import json
import math
import pathlib
import sqlite3
import sys
import zipfile
import torch
from safetensors.torch import load_file

import language70 as l
import corpus70 as data
import pairs69 as p
import verify69 as prior
from compare69 import changes
from model import require,equal
from verify63_continuation import verify_manifest

PANELS=(*l.prev.PANEL,*l.EXTRA)


def read(path):
    return json.loads(path.read_bytes())


def exposures(trace,schedule,manifest):
    require(len(trace)==6000 and trace[5980:]==trace[5960:5980],'recovery trace')
    counts=collections.Counter()
    replay=collections.Counter()
    seen=collections.defaultdict(collections.Counter)
    hard=collections.Counter()
    full=collections.Counter()
    matched=collections.Counter()
    padded=0
    for i,batch in enumerate(trace):
        source=schedule[i if i<5980 else i-20]
        require(len(batch)==8 and [case[2] for case in batch]==[0,1,2,0,1,2,0,1],'batch')
        width=max(len(p.words(z[k])) for z in source for k in ('a','b'))
        require(width<=64,'width')
        padded+=32*width
        if i<5980:
            for j in (0,3):
                if len({z['a'] for z in source[j:j+3]})==1:
                    matched[source[j]['source']]+=1
        for (s,idx,y),z in zip(batch,source,strict=True):
            require((s,idx,y)==(z['source'],z['index'],z['label']) and z['split']=='train','trace identity')
            require(s in data.SOURCES,'training source')
            if i>=5980:
                replay[s]+=1
                continue
            counts[s]+=1
            seen[s][idx]+=1
            a,b=(set(p.words(z[k])) for k in ('a','b'))
            if len(a&b)*5>=len(b)*4:
                hard[s+'/'+str(y)]+=1
            if not b-a:
                full[s+'/'+str(y)]+=1
    unique={s:len(v) for s,v in seen.items()}
    require(counts==dict(snli=17940,mnli=17940,paws=11960) and
            replay==dict(snli=60,mnli=60,paws=40),'exposure counts')
    for s in data.SOURCES:
        stats=manifest['stats'][s]
        require(unique[s]==stats['unique'] and max(seen[s].values())<=4,'unique coverage')
        if s!='paws':
            ns=stats['strata']
            require(matched[s]>=ns['matched'],'matched premise count')
            for k in range(3):
                require(hard[s+'/'+str(k)]==ns['full']+ns['high'] and
                        full[s+'/'+str(k)]==ns['full'],'overlap balance')
    require(4*padded<=49152000,'padded positions')
    return dict(primary=counts,replay=replay,unique=unique,high_overlap=hard,
                contained=full,same_premise=matched,padded_positions_including_replay=padded,
                trace_sha256=p.digest(trace))


def state(folder,arm,sh,final):
    step=5980 if final else 5960
    path=folder/('checkpoint.pt' if final else 'resume.pt')
    # Check on-disk precision before state_dict conversion can cast the data.
    raw=torch.load(path,map_location='cpu',weights_only=True)
    require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in raw['model'].values()),'finite FP32')
    require(raw['rng'].dtype==torch.uint8 and raw['rng'].numel()>0,'RNG')
    for st in raw['optimizer']['state'].values():
        require(st['step'].item()==step and all(t.dtype==torch.float32 and torch.isfinite(t).all()
                for t in st.values()),'optimizer data')
    m,o=l.restore(path,arm,step,sh)
    require(len(o.state)==len(list(m.parameters())),'optimizer coverage')
    for w in m.parameters():
        st=o.state[w]
        require(all(st[k].shape==w.shape for k in ('exp_avg','exp_avg_sq')),'moment shape')
    if final:
        saved=load_file(str(folder/'weights.safetensors'))
        require(equal(m.state_dict(),saved) and all(v.dtype==torch.float32 for v in saved.values()),'binary')
    return m.eval(),len(o.state)


def check_outputs(report,pred,nll,delta):
    require(delta<=2e-5 and math.isfinite(nll) and abs(report['nll']-nll)<=2e-5,'parity or NLL')
    require(0<=report['max_delta']<=2e-5 and report['agreement']==32,'original FP32')
    require(report['predictions']==pred,'prediction identity')


@torch.inference_mode()
def score(m,arm,held,reports,legacy=False):
    require(set(reports)==(set(l.prev.PANEL) if legacy else set(PANELS)),'reports')
    summaries={}
    predictions={}
    for key in PANELS:
        rs=held[key]
        task=int(key.startswith('paws'))
        context=arm.startswith('context')
        def infer(rows):
            inputs=l.prev.batch(rows,context) if legacy else l.batch(rows,context)[0]
            return m(*inputs)[task]
        logits=torch.cat([infer(rs[i:i+17]) for i in range(0,len(rs),17)])
        single=torch.cat([infer([z]) for z in rs[:32]])
        delta=float((logits[:32]-single).abs().max())
        require(delta<=2e-5 and torch.equal(logits[:32].argmax(1),single.argmax(1)),'inference parity')
        prob=logits.double().softmax(1)
        pred=logits.argmax(1)
        if key=='hans/test':
            prob=torch.stack([prob[:,0],prob[:,1]+prob[:,2]],1)
            pred=pred.ne(0).long()
        n=prob.shape[1]
        y=torch.tensor([z['label'] for z in rs])
        nll=float(-prob[torch.arange(len(rs)),y].log().mean())
        matrix=torch.bincount(y*n+pred,minlength=n*n).view(n,n)
        cases=[[z['index'],z['label'],k] for z,k in zip(rs,pred.tolist(),strict=True)]
        predictions[key]=cases
        require(math.isfinite(nll) and len({z['index'] for z in rs})==len(rs),'panel rows')
        if key in reports:
            report=reports[key]
            prior.reconcile(key,rs,report)
            check_outputs(report,cases,nll,delta)
        summary=dict(count=len(rs),exact=int(matrix.trace()),confusion=matrix.tolist(),
                     nll=nll,max_delta=delta,diagnostics=prior.diagnostics(rs,cases),
                     prediction_sha256=p.digest(cases))
        if key in reports:
            summary['groups']=report['groups']
            summary['original_max_delta']=report['max_delta']
        summaries[key]=summary
    return summaries,predictions


def parse_targets(cache,held):
    # Separate held-out parse targets. Only the text is fed to the model.
    rows=held['snli/test']+held['snli/hard_test']
    by_id={z['index']:z for z in rows}
    require(len(by_id)==len(rows),'SNLI test disjointness')
    result=[]
    with zipfile.ZipFile(pathlib.Path(cache)/'snli.zip') as src:
        with src.open('snli_1.0/snli_1.0_test.jsonl') as stream:
            for i,line in enumerate(stream):
                if i not in by_id:
                    continue
                raw=json.loads(line)
                z=by_id[i]
                require((raw['sentence1'],raw['sentence2'],raw['pairID'])==(z['a'],z['b'],z['id']),'parse source')
                roles=[data.roles(raw['sentence1_parse'],z['a']),data.roles(raw['sentence2_parse'],z['b'])]
                result.append(dict(z,roles=roles))
    require(len(result)==len(rows),'parse rows')
    return result


@torch.inference_mode()
def syntax(m,arm,rows):
    context=arm.startswith('context')
    matrix=torch.zeros(4,4,dtype=torch.long)
    for i in range(0,len(rows),24):
        g=rows[i:i+24]
        x,_=l.batch(g,context)
        pred=m(*x)[2].argmax(-1)
        labelled,target=l.batch(g,context,True)
        require(equal(labelled,x),'role label leakage')
        valid=target.ge(0)
        matrix+=torch.bincount(4*target[valid]+pred[valid],minlength=16).view(4,4)
    require(bool((matrix.sum(1)>0).all()),'tag coverage')
    return dict(labels=['other','clause_np_noun','vp_np_noun','verb'],tokens=int(matrix.sum()),
                exact=int(matrix.trace()),confusion=matrix.tolist())


def compare(preds):
    result={}
    for a,b in [('lexical_ce','context_ce'),('lexical_split','context_split'),
                ('lexical_ce','lexical_split'),('context_ce','context_split'),
                ('f69_context_ce','context_ce'),('f69_context_margin','context_split')]:
        panels={}
        for k in PANELS:
            c=changes(preds[a][k],preds[b][k])
            gains=sum(z['gained'] for z in c.values())
            losses=sum(z['lost'] for z in c.values())
            panels[k]=dict(gains=gains,losses=losses,net=gains-losses,labels=c)
        result[a+' to '+b]=panels
    return result


def ledger_check(root):
    ledger=read(root/'ledger.json')
    with sqlite3.connect('file:'+str(root/'ledger.sqlite')+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','integrity')
        require(ledger==[dict(r) for r in db.execute('SELECT * FROM work ORDER BY arm')],'SQLite')
    require([r['arm'] for r in ledger]==sorted(data.ARMS),'arms')
    for r in ledger:
        require((r['primary_updates'],r['replay_updates'],r['positions'],r['status'])==
                (5980,20,12288000,'complete') and 0<r['cpu']<=1800,'workload')
    require(sum(r['positions'] for r in ledger)==49152000 and sum(r['cpu'] for r in ledger)<=43200,'budget')
    return ledger


def main(*args):
    *source,cache,a69,learn69,root,pin,out=args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=pathlib.Path(root)
    hashes=verify_manifest(root)
    require(len(hashes)==25 and hashes['manifest.json']==l.CORPUS,'learning manifest')
    held,schedule,scope=l.inputs(source)
    require(read(root/'scope.json')==scope,'scope')
    sh=p.digest(scope)
    manifest=read(root/'manifest.json')
    ledger=ledger_check(root)
    targets=parse_targets(cache,held)
    summaries={}
    preds={}
    exposure=None
    for r in ledger:
        arm=r['arm']
        folder=root/arm
        b=read(folder/'benchmark.json')
        require(b['arm']==arm and r['cpu']==b['cpu'] and b['scope']==sh and b['promotion'] is False,'report')
        trace=exposures(read(folder/'trace.json'),schedule,manifest)
        require(exposure is None or exposure==trace,'unmatched examples')
        exposure=trace
        a,c=b['recovery_losses']
        require(b['recovery_bit_exact'] is True and len(a)==20 and a==c and all(map(math.isfinite,a)),'recovery')
        state(folder,arm,sh,False)
        m,n=state(folder,arm,sh,True)
        require(sum(w.numel() for w in m.parameters())==b['parameters'],'parameters')
        panels,preds[arm]=score(m,arm,held,b['panels'])
        summaries[arm]=dict(panels=panels,parameters=b['parameters'],tensors=len(m.state_dict()),
                            optimizer_states=n,syntax=syntax(m,arm,targets))
    require(len({z['parameters'] for z in summaries.values()})==1,'matched capacity')
    # Re-execute the frozen F69 controls on every old and fresh panel.
    learn69=pathlib.Path(learn69)
    require(data.c.filehash(a69)==data.AUDIT and verify_manifest(learn69)==read(pathlib.Path(a69))['hashes'],
            'F69 immutable control')
    frozen={}
    for arm in p.ARMS:
        m=l.prev.PairNet()
        m.load_state_dict(load_file(str(learn69/arm/'weights.safetensors')))
        m.requires_grad_(False).eval()
        reports=read(learn69/arm/'benchmark.json')['panels']
        frozen[arm],preds['f69_'+arm]=score(m,arm,held,reports,True)
    report=dict(retained_commit=pin,hashes=hashes,scope=scope,ledger=ledger,exposure_per_arm=exposure,
                reports=summaries,frozen69=frozen,paired=compare(preds),optimizer_updates=0,
                training_admission=0,promotion=False)
    pathlib.Path(out).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print('F70_AUDIT_PASS',pin,len(hashes),sum(r['cpu'] for r in ledger),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
