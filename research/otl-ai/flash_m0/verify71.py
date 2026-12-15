"""Recompute all released measurements on an independent CPU. No updates."""
import collections
import json
import math
import pathlib
import sqlite3
import sys
import torch
from safetensors.torch import load_file
import corpus71 as data
import language71 as l
import verify70 as base
import verify69 as prior
import pairs69 as p
from compare69 import changes
from model import equal,require
from verify63_continuation import verify_manifest
from verify70 import read,check_outputs

PANELS=(*base.PANELS,l.TRIPLES)


def exposures(trace,schedule,manifest,mode):
    require(len(trace)==6000 and trace[5980:]==trace[5960:5980],'replay')
    totals=collections.Counter()
    repeats=collections.Counter()
    seen=collections.defaultdict(collections.Counter)
    high=collections.Counter()
    widths=0
    slots=set(manifest['slots'])
    for i,records in enumerate(trace):
        step=i if i<5980 else i-20
        rows=schedule[step]
        bind=mode=='bind' and step in slots
        expected=['snli']*3+['mnli']*3+(['binding'] if bind else ['paws'])*2
        require([r[0] for r in records]==expected and [r[2] for r in records]==[0,1,2,0,1,2,0,1],'track')
        w=max(len(p.words(z[k])) for z in rows for k in ('a','b'))
        require(0<w<=64,'width')
        widths+=32*w
        for (s,idx,y),z in zip(records,rows,strict=True):
            require((s,idx,y)==(z['source'],z['index'],z['label']) and z['split']=='train','row')
            if i>=5980:
                repeats[s]+=1
                continue
            totals[s]+=1
            seen[s][idx]+=1
            if s in ('snli','mnli'):
                a,b=(set(p.words(z[k])) for k in ('a','b'))
                if len(a&b)*5>=4*len(b):
                    high[s+'/'+str(y)]+=1
    n=2*len(slots) if mode=='bind' else 0
    require(totals==collections.Counter(snli=17940,mnli=17940,paws=11960-n,binding=n)
            and sum(repeats.values())==160,'exposure budget')
    for s,count in [('snli',1952),('mnli',1860)]:
        require(all(high[s+'/'+str(i)]==count for i in range(3)),'label coverage')
    require(max(max(v.values()) for v in seen.values())<=4 and widths<=12288000,'repetition or positions')
    return dict(primary=totals,replay=repeats,unique={s:len(x) for s,x in seen.items()},
                high_overlap=high,padded_positions_including_replay=widths,sha256=p.digest(trace))


def check_sources(local,exercises,probe):
    # Bind both members of every training exercise directly to the authenticated
    # F70 row and parse, bypassing the F71 sampling and schedule code.
    rows={(z['source'],z['index']):z for g in local['training'].values() for z in g}
    identities=set()
    for z in exercises:
        raw=rows[z['source'],z['index']]
        i=('a','b').index(z['side'])
        w=p.words(raw[z['side']])
        tags=raw['roles'][i]
        a,b=tags.index(1),tags.index(2)
        v=max(k for k in range(a+1,b) if tags[k]==3)
        require(z['split']==raw['split']=='train' and raw[z['side']]==z['a']
                and z['b']==' '.join(w[:b+1]) and z['foil']==' '.join(w[v+1:b+1]+w[a+1:v+1]+w[:a+1]),
                'role derivation')
        require(w[v]==z['verb'] and a<v<b and w[a]!=w[b],'predicate or head')
        identities.update(data.identity(z)['hashes'])
    require(not identities.intersection(h for z in probe for h in data.identity(z)['hashes']),'role leakage')


def ranking(values,probe,verbs):
    require(len(values)==2*len(probe) and all(math.isfinite(v) for v in values),'support scores')
    results={}
    for i,z in enumerate(probe):
        a,b=values[2*i:2*i+2]
        for key in ('all','trimmed' if z['trimmed'] else 'full',
                    'verb_seen' if z['verb'] in verbs else 'verb_unseen'):
            c=results.setdefault(key,dict(count=0,preferred=0,tied=0,inverted=0,both_binary_correct=0))
            c['count']+=1
            c['preferred']+=int(a-b>2e-5)
            c['tied']+=int(abs(a-b)<=2e-5)
            c['inverted']+=int(b-a>2e-5)
            c['both_binary_correct']+=int(a>0 and b<0)
    return results


@torch.inference_mode()
def role_probe(m,arm,probe,local,recorded=None):
    logits=[]
    for i in range(0,len(probe),23):
        x,_=l.batch(probe[i:i+23],arm.startswith('context'))
        logits.append(m(*x)[0].double())
    values=torch.cat(logits)
    support=(values[:,0]-values[:,1:].logsumexp(1)).tolist()
    if recorded is not None:
        delta=max(abs(a-b) for a,b in zip(support,recorded,strict=True))
        require(delta<=2e-5,'role reproduction')
    else:
        delta=None
    verbs={z['verb'] for z in local['exercises']}
    result=ranking(support,local['probe'],verbs)
    if arm.startswith('lexical'):
        require(result['all']['tied']==len(local['probe']),'lexical order leak')
    return dict(groups=result,max_delta=delta,score_sha256=p.digest(support))


def triplet_scores(cases):
    require(len(cases)%3==0,'partial triplet')
    exact=unique=neutral_contradiction=0
    for i in range(0,len(cases),3):
        r=cases[i:i+3]
        require([z[1] for z in r]==[0,1,2],'triplet labels')
        pred=[z[2] for z in r]
        exact+=int(pred==[0,1,2])
        unique+=int(len(set(pred))==3)
        neutral_contradiction+=int(pred[1:]==[1,2])
    return dict(count=len(cases)//3,complete=exact,three_distinct_predictions=unique,
                both_neutral_and_contradiction=neutral_contradiction)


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


@torch.inference_mode()
def score(m,arm,held,reports,legacy=False):
    require(set(reports)==(set(base.PANELS) if legacy else set(PANELS)),'reports')
    summaries={}
    predictions={}
    for key in PANELS:
        rs=held[key]
        task=int(key.startswith('paws'))
        context=arm.startswith('context')
        def infer(rows):
            inputs=l.batch(rows,context)[0]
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


def compare(preds):
    out={}
    for a,b in [('lexical_pair','context_pair'),('lexical_bind','context_bind'),
                ('lexical_pair','lexical_bind'),('context_pair','context_bind'),
                ('f70_context_split','context_pair'),('f70_context_split','context_bind')]:
        panels={}
        for k in PANELS:
            c=changes(preds[a][k],preds[b][k])
            wins=sum(z['gained'] for z in c.values())
            losses=sum(z['lost'] for z in c.values())
            panels[k]=dict(gains=wins,losses=losses,net=wins-losses,labels=c)
        out[a+' to '+b]=panels
    return out


def main(*args):
    *source,cache,a70,learn70,root,pin,out=args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=pathlib.Path(root)
    hashes=verify_manifest(root)
    require(len(hashes)==25 and hashes['manifest.json']==l.CORPUS,'files')
    held,probe,schedules,scope=l.inputs(source)
    require(read(root/'scope.json')==scope,'scope')
    local=read(pathlib.Path(source[-2])/'local.json')
    check_sources(read(pathlib.Path(source[-4])/'local.json'),local['exercises'],local['probe'])
    sh=p.digest(scope)
    manifest=read(root/'manifest.json')
    ledger=ledger_check(root)
    targets=base.parse_targets(cache,held)
    summaries={}
    preds={}
    exposure={}
    for r in ledger:
        arm=r['arm']
        mode=arm.split('_')[1]
        folder=root/arm
        b=read(folder/'benchmark.json')
        require(b['arm']==arm and r['cpu']==b['cpu'] and b['scope']==sh and b['promotion'] is False,'binding')
        trace=exposures(read(folder/'trace.json'),schedules[mode],manifest,mode)
        require(mode not in exposure or trace==exposure[mode],'matched exposure')
        exposure[mode]=trace
        a,c=b['recovery_losses']
        require(b['recovery_bit_exact'] is True and len(a)==20 and a==c and all(map(math.isfinite,a)),'recovery')
        state(folder,arm,sh,False)
        m,n=state(folder,arm,sh,True)
        require(sum(w.numel() for w in m.parameters())==b['parameters'],'parameters')
        panels,preds[arm]=score(m,arm,held,b['panels'])
        summaries[arm]=dict(panels=panels,parameters=b['parameters'],tensors=len(m.state_dict()),
                            optimizer_states=n,syntax=base.syntax(m,arm,targets),
                            triplets=triplet_scores(preds[arm][l.TRIPLES]),
                            structural=role_probe(m,arm,probe,local,b['probe_scores']))
    require(len({r['parameters'] for r in summaries.values()})==1,'capacity')
    learn70=pathlib.Path(learn70)
    require(data.c.filehash(a70)==data.AUDIT and verify_manifest(learn70)==read(pathlib.Path(a70))['hashes'],
            'F70 control')
    frozen={}
    for arm in data.parent.ARMS:
        m=l.old.RoleNet(arm.endswith('split'))
        m.load_state_dict(load_file(str(learn70/arm/'weights.safetensors')))
        m.requires_grad_(False).eval()
        reports=read(learn70/arm/'benchmark.json')['panels']
        panels,previous=score(m,arm,held,reports,True)
        preds['f70_'+arm]=previous
        frozen[arm]=dict(panels=panels,triplets=triplet_scores(previous[l.TRIPLES]),
                         structural=role_probe(m,arm,probe,local))
    report=dict(retained_commit=pin,hashes=hashes,scope=scope,ledger=ledger,exposure_by_mode=exposure,
                reports=summaries,frozen70=frozen,paired=compare(preds),optimizer_updates=0,
                training_admission=0,promotion=False)
    pathlib.Path(out).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print('F71_AUDIT_PASS',pin,len(hashes),sum(r['cpu'] for r in ledger),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
