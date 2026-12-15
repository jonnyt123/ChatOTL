"""F77 independent read-only audit; exact controlled F76 replication gate."""
import json
import pathlib
import sys
import math
import torch
from safetensors.torch import load_file
from model import equal,require
import language77 as l
import verify75 as v
import pairs69 as p
from analyze74 import triplet_check,fresh_check
from analyze72 import matrix
from compare69 import changes

def exact_control(current,prior,arm,step,current_scope,prior_scope):
    for z,s in ((current,current_scope),(prior,prior_scope)):
        require((z['arm'],z['step'],z['scope'])==(arm,step,s),'snapshot identity')
    # Scope differs by experiment identity; every actual training state must match.
    require(equal({k:z for k,z in current.items() if k!='scope'},
                  {k:z for k,z in prior.items() if k!='scope'}),'exact F76 controlled checkpoint reproduction')

def state(folder,arm,step,scope):
    path=folder/('checkpoint.pt' if step==5980 else 'resume.pt')
    raw=torch.load(path,map_location='cpu',weights_only=True)
    require(raw['rng'].dtype==torch.uint8 and raw['rng'].numel()>0,'RNG')
    require(len(raw['model'])==len(raw['optimizer']['state'])==13,'tensor coverage')
    require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in raw['model'].values()),'FP32')
    require(all(st['step'].item()==step and all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in st.values()) for st in raw['optimizer']['state'].values()),'optimizer')
    m,o=l.restore(path,arm,step,scope)
    require(len(o.state)==13 and sum(w.numel() for w in m.parameters())==329977,'capacity')
    for w in m.parameters():
        require(all(o.state[w][k].shape==w.shape for k in ('exp_avg','exp_avg_sq')),'moment shape')
    if step==5980:require(equal(load_file(str(folder/'weights.safetensors')),raw['model']),'stored weights')
    return raw,m.eval()

def ledger_check(ledger):
    require([z['arm'] for z in ledger]==list(l.ARMS),'arms')
    require(all((z['primary_updates'],z['replay_updates'],z['positions'],z['status'])==(5980,20,12288000,'complete') and 0<z['cpu']<=1800 for z in ledger),'ledger')
    require(sum(z['positions'] for z in ledger)==49152000 and sum(z['cpu'] for z in ledger)<=43200,'budget')

def run(*args):
    *source,pin,learn,old,old_audit,out=args
    l.previous.controlled()
    learn,old=map(pathlib.Path,(learn,old))
    history=v.read(pathlib.Path(old_audit))
    require(history['replication_passed'] is True and history['promotion'] is False and history['budget_available_positions']==0,'historical closure')
    hashes=v.verify_manifest(learn)
    require(len(hashes)==26 and hashes['manifest.json']==history['scope']['manifest'],'learning hashes')
    require(v.verify_manifest(old)==history['hashes']['a'],'F76 checkpoint hashes')
    held,probe,schedules,scope=l.inputs(source,pin)
    require(v.read(learn/'scope.json')==scope and len(held)==12 and fresh_check(scope['fresh76'])==360,'scope')
    require(v.read(old/'scope.json')==history['scope'],'historical scope')
    sh,osh=p.digest(scope),p.digest(history['scope'])
    local=v.read(pathlib.Path(source[-3])/'local.json')
    v.check_sources(v.read(pathlib.Path(source[-5])/'local.json'),local['exercises'],local['probe'])
    ledger=v.read(learn/'ledger.json')
    ledger_check(ledger)
    reports,predictions,frozen,controls={},{},{},{}
    for entry in ledger:
        arm=entry['arm']
        folder=learn/arm
        b=v.read(folder/'benchmark.json')
        require(b['arm']==arm and b['scope']==sh and b['cpu']==entry['cpu'] and b['promotion'] is False,'benchmark')
        exposure=v.exposures(v.read(folder/'trace.json'),schedules['bind'],v.read(learn/'manifest.json'),'bind')
        require(exposure==history['exposure'],'matched exposure')
        require(b['recovery_bit_exact'] is True and len(b['recovery_losses'][0])==20 and b['recovery_losses'][0]==b['recovery_losses'][1] and all(map(math.isfinite,b['recovery_losses'][0])),'recovery')
        resume,_=state(folder,arm,5960,sh)
        final,m=state(folder,arm,5980,sh)
        panels,predictions[arm]=v.score(m,arm,held,b['panels'])
        reports[arm]=dict(panels=panels,tensors=13,optimizer_states=13,structural=v.role_probe(m,arm,probe,local,b['probe_scores']),binary_diagnostics=v.binary_panels(m,arm,held))
        if '_control_' in arm:
            oldfolder=old/arm
            for raw,file,step in ((resume,'resume.pt',5960),(final,'checkpoint.pt',5980)):
                exact_control(raw,torch.load(oldfolder/file,map_location='cpu',weights_only=True),arm,step,sh,osh)
            ob=v.read(oldfolder/'benchmark.json')
            require(b['recovery_losses']==ob['recovery_losses'] and b['panels']==ob['panels'] and b['probe_scores']==ob['probe_scores'],'exact F76 recorded evaluation reproduction')
            fm,_=l.previous.l.init(arm)
            fm.load_state_dict(load_file(str(oldfolder/'weights.safetensors')))
            fm.requires_grad_(False).eval()
            key='f76_'+arm
            fp,predictions[key]=v.score(fm,arm,held,ob['panels'])
            require(predictions[key]==predictions[arm] and all(fp[k]['prediction_sha256']==history['reports']['a_'+arm]['panels'][k]['prediction_sha256'] for k in held),'F76 frozen predictions')
            frozen[key]=dict(panels=fp,structural=v.role_probe(fm,arm,probe,local,ob['probe_scores']))
            controls[arm]=dict(exact_resume=True,exact_final=True,exact_optimizer=True,exact_rng=True,exact_predictions=True)
    best=dict(history['prior_panel_best'])
    for k in held:
        best[k]=max(best.get(k,0),*(r['panels'][k]['exact'] for r in history['reports'].values()))
    for name,r in {**reports,**frozen}.items():
        r['fresh76_triplets']=v.triplet_scores(predictions[name]['snli/fresh76_dev'])
        r['fresh73_triplets']=v.triplet_scores(predictions[name]['snli/fresh73_dev'])
        r['historical_triplets']=v.triplet_scores(predictions[name]['snli/contrast_dev'])
        for k,q in r['panels'].items():
            require(matrix(q['confusion'],2 if k.startswith(('paws','hans')) else 3)==(q['count'],q['exact']) and q['max_delta']<=2e-5,'panel integrity')
        triplet_check(r['fresh76_triplets'],120,r['panels']['snli/fresh76_dev']['exact'])
        r['historical_nonregression']=all(r['panels'][k]['exact']>=b for k,b in best.items())
    paired={}
    for suffix in ('a','b'):
        a,b='context_control_'+suffix,'context_evidence_'+suffix
        paired[a+' to '+b]={k:changes(predictions[a][k],predictions[b][k]) for k in held}
    effects={k:[reports['context_evidence_'+s]['panels'][k]['exact']-reports['context_control_'+s]['panels'][k]['exact'] for s in ('a','b')] for k in held}
    result=dict(scope=scope,hashes=hashes,ledger=ledger,exposure=exposure,reports=reports,frozen76=frozen,controls=controls,paired=paired,effects=effects,
                prior_panel_best=best,qualification=history['qualification'],optimizer_updates=0,budget_available_positions=0,
                charged_positions=49152000,primary_updates=23920,replay_updates=80,training_admission=0,final_evaluation_admission=0,promotion=False)
    pathlib.Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('F77_INDEPENDENT_PASS',len(reports),len(frozen),len(held),flush=True)

if __name__=='__main__':
    run(*sys.argv[1:])
