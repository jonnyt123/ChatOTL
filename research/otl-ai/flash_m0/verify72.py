"""Independent F72 checks. No optimizer updates or threshold changes."""
import json
import pathlib
import sqlite3
import sys
import math
import torch
from safetensors.torch import load_file
import language72 as l
import language71 as prior_model
import verify71 as v
from verify71 import read,exposures,check_sources,score,role_probe,triplet_scores
from verify63_continuation import verify_manifest
from model import equal,require
import pairs69 as p
from compare69 import changes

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


def ledger_check(root):
    ledger=read(root/'ledger.json')
    with sqlite3.connect('file:'+str(root/'ledger.sqlite')+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','integrity')
        require(ledger==[dict(r) for r in db.execute('SELECT * FROM work ORDER BY arm')],'SQLite')
    require([r['arm'] for r in ledger]==sorted(l.ARMS),'arms')
    for r in ledger:
        require((r['primary_updates'],r['replay_updates'],r['positions'],r['status'])==
                (5980,20,12288000,'complete') and 0<r['cpu']<=1800,'workload')
    require(sum(r['positions'] for r in ledger)==49152000 and sum(r['cpu'] for r in ledger)<=43200,'budget')
    return ledger




def binary_counts(logits,y):
    # Alternate mass decision is diagnostic only; historical metric is unchanged.
    require(logits.ndim==2 and logits.shape[1]==3 and len(y)==len(logits),'binary input')
    require(torch.isfinite(logits).all() and ((y>=0)&(y<=2)).all(),'binary values')
    y=y.ne(0).long()
    historical=logits.argmax(1).ne(0).long()
    mass=logits[:,1:].logsumexp(1).gt(logits[:,0]).long()
    def matrix(pred):
        return torch.bincount(y*2+pred,minlength=4).view(2,2).tolist()
    return dict(historical=matrix(historical),mass_diagnostic=matrix(mass),
                disagreements=int(historical.ne(mass).sum()),count=len(y))

@torch.inference_mode()
def binary_panels(m,arm,held):
    out={}
    for key,rows in held.items():
        if key.startswith('paws'):
            continue
        logits=torch.cat([m(*l.batch(rows[i:i+19],arm.startswith('context'))[0])[0].double()
                          for i in range(0,len(rows),19)])
        out[key]=binary_counts(logits,torch.tensor([z['label'] for z in rows]))
    return out

def main(*args):
    *source,cache,previous_audit,previous_learn,root,pin,out=args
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
    targets=v.base.parse_targets(cache,held)
    reports={}
    preds={}
    exposure=None
    for r in ledger:
        arm=r['arm']
        folder=root/arm
        b=read(folder/'benchmark.json')
        require(b['arm']==arm and r['cpu']==b['cpu'] and b['scope']==sh and b['promotion'] is False,'binding')
        trace=exposures(read(folder/'trace.json'),schedules['bind'],manifest,'bind')
        require(exposure is None or trace==exposure,'matched exposure')
        exposure=trace
        a,c=b['recovery_losses']
        require(b['recovery_bit_exact'] is True and len(a)==20 and a==c and all(map(math.isfinite,a)),'recovery')
        state(folder,arm,sh,False)
        m,n=state(folder,arm,sh,True)
        require(sum(w.numel() for w in m.parameters())==b['parameters']==329977,'capacity')
        panels,preds[arm]=score(m,arm,held,b['panels'])
        reports[arm]=dict(panels=panels,parameters=b['parameters'],tensors=len(m.state_dict()),
                          optimizer_states=n,syntax=v.base.syntax(m,arm,targets),
                          binary_diagnostics=binary_panels(m,arm,held),triplets=triplet_scores(preds[arm][prior_model.TRIPLES]),
                          structural=role_probe(m,arm,probe,local,b['probe_scores']))
    previous_learn=pathlib.Path(previous_learn)
    require(l.d.c.filehash(previous_audit)==l.PARENT_AUDIT and
            verify_manifest(previous_learn)==read(pathlib.Path(previous_audit))['hashes'],'historical control')
    frozen={}
    for arm in l.d.ARMS:
        m=prior_model.BindingNet()
        m.load_state_dict(load_file(str(previous_learn/arm/'weights.safetensors')))
        m.requires_grad_(False).eval()
        panels,preds['f71_'+arm]=score(m,arm,held,read(previous_learn/arm/'benchmark.json')['panels'])
        frozen[arm]=dict(panels=panels,binary_diagnostics=binary_panels(m,arm,held),triplets=triplet_scores(preds['f71_'+arm][prior_model.TRIPLES]),
                         structural=role_probe(m,arm,probe,local))
    paired={}
    for a,b in [('lexical_control','lexical_margin'),('context_control','context_margin'),
                ('lexical_margin','context_margin'),('f71_context_bind','context_margin'),
                ('f71_context_pair','context_margin')]:
        paired[a+' to '+b]={k:changes(preds[a][k],preds[b][k]) for k in held}
    result=dict(retained_commit=pin,hashes=hashes,scope=scope,ledger=ledger,exposure=exposure,
                reports=reports,frozen71=frozen,paired=paired,optimizer_updates=0,training_admission=0,promotion=False)
    pathlib.Path(out).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print('F72_AUDIT_PASS',pin,len(hashes),sum(r['cpu'] for r in ledger),flush=True)

if __name__=='__main__':
    main(*sys.argv[1:])
