"""F78 independent read-only audit. Retain diagnostic evidence before the mandatory strict gate."""
import json
import pathlib
import sys
import math
import torch
from safetensors.torch import load_file
from model import equal,require
import language78 as l
import language77 as previous77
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

def compare_state(current,prior,arm,step,current_scope,prior_scope):
    for z,s in ((current,current_scope),(prior,prior_scope)):
        require((z['arm'],z['step'],z['scope'])==(arm,step,s),'snapshot identity')
    require(set(current)==set(prior),'snapshot fields')
    require(set(current['model'])==set(prior['model']),'model coverage')
    require(set(current['optimizer']['state'])==set(prior['optimizer']['state']),'optimizer coverage')
    fields={k:equal(current[k],prior[k]) for k in current if k!='scope'}
    model_delta={}
    for k,t in current['model'].items():
        u=prior['model'][k]
        require(t.shape==u.shape and t.dtype==u.dtype==torch.float32,'historical tensor shape')
        model_delta[k]=dict(exact=equal(t,u),max_abs_delta=float((t-u).abs().max()))
    opt_delta={}
    for k,st in current['optimizer']['state'].items():
        q=prior['optimizer']['state'][k]
        require(set(st)==set(q),'optimizer fields')
        for j,t in st.items():
            require(t.shape==q[j].shape and t.dtype==q[j].dtype==torch.float32,'optimizer shape')
        opt_delta[str(k)]={j:dict(exact=equal(t,q[j]),max_abs_delta=float((t-q[j]).abs().max())) for j,t in st.items()}
    return dict(exact=all(fields.values()),fields=fields,model=model_delta,optimizer=opt_delta)

def gate(result):
    # This is intentionally separate from diagnostic retention. No tolerances
    # are allowed for state reproduction; inference parity is a different gate.
    require(result['control_reproduction'] is True and len(result['controls'])==2
            and all(z['exact_resume'] and z['exact_final'] and z['exact_optimizer']
                    and z['exact_rng'] and z['exact_predictions'] and z['exact_recorded_evaluation']
                    for z in result['controls'].values()),'exact F76 controlled checkpoint reproduction')
    require(result['optimizer_updates']==result['training_admission']==result['final_evaluation_admission']==0
            and result['promotion'] is False,'audit disposition')

def run(*args):
    *source,pin,learn,old,old_audit,learn77,audit77,out=args
    l.previous.controlled()
    learn,old,learn77=map(pathlib.Path,(learn,old,learn77))
    history=v.read(pathlib.Path(old_audit))
    h77=v.read(pathlib.Path(audit77))
    require(history['replication_passed'] is True and history['promotion'] is False and history['budget_available_positions']==0,'F76 closure')
    require(h77['promotion'] is False and h77['budget_available_positions']==0
            and all(all(z.values()) for z in h77['controls'].values()) and h77['qualification']==history['qualification'],'F77 closure')
    hashes=v.verify_manifest(learn)
    require(len(hashes)==26 and hashes['manifest.json']==history['scope']['manifest'],'learning hashes')
    require(v.verify_manifest(old)==history['hashes']['a'],'F76 checkpoint hashes')
    require(v.verify_manifest(learn77)==h77['hashes'],'F77 checkpoint hashes')
    held,probe,schedules,scope=l.inputs(source,pin)
    require(v.read(learn/'scope.json')==scope and len(held)==12 and fresh_check(scope['fresh76'])==360,'scope')
    require(v.read(old/'scope.json')==history['scope'] and v.read(learn77/'scope.json')==h77['scope'],'historical scope')
    sh,osh=p.digest(scope),p.digest(history['scope'])
    local=v.read(pathlib.Path(source[-3])/'local.json')
    v.check_sources(v.read(pathlib.Path(source[-5])/'local.json'),local['exercises'],local['probe'])
    ledger=v.read(learn/'ledger.json')
    ledger_check(ledger)
    reports,predictions,frozen,controls,drift={},{},{},{},{}
    for entry in ledger:
        arm=entry['arm']
        folder=learn/arm
        b=v.read(folder/'benchmark.json')
        require(b['arm']==arm and b['scope']==sh and b['cpu']==entry['cpu'] and b['promotion'] is False,'benchmark')
        exposure=v.exposures(v.read(folder/'trace.json'),schedules['bind'],v.read(learn/'manifest.json'),'bind')
        require(exposure==history['exposure']==h77['exposure'],'matched exposure')
        require(b['recovery_bit_exact'] is True and len(b['recovery_losses'][0])==20 and b['recovery_losses'][0]==b['recovery_losses'][1] and all(map(math.isfinite,b['recovery_losses'][0])),'recovery')
        resume,_=state(folder,arm,5960,sh)
        final,m=state(folder,arm,5980,sh)
        panels,predictions[arm]=v.score(m,arm,held,b['panels'])
        reports[arm]=dict(panels=panels,tensors=13,optimizer_states=13,structural=v.role_probe(m,arm,probe,local,b['probe_scores']),binary_diagnostics=v.binary_panels(m,arm,held))
        if '_control_' in arm:
            oldfolder=old/arm
            snapshots={}
            for raw,file,step in ((resume,'resume.pt',5960),(final,'checkpoint.pt',5980)):
                snapshots[file]=compare_state(raw,torch.load(oldfolder/file,map_location='cpu',weights_only=True),arm,step,sh,osh)
            ob=v.read(oldfolder/'benchmark.json')
            fm,_=l.previous.l.init(arm)
            fm.load_state_dict(load_file(str(oldfolder/'weights.safetensors')))
            fm.requires_grad_(False).eval()
            key='f76_'+arm
            fp,predictions[key]=v.score(fm,arm,held,ob['panels'])
            require(all(fp[k]['prediction_sha256']==history['reports']['a_'+arm]['panels'][k]['prediction_sha256'] for k in held),'F76 frozen predictions')
            frozen[key]=dict(panels=fp,structural=v.role_probe(fm,arm,probe,local,ob['probe_scores']))
            controls[arm]=dict(exact_resume=snapshots['resume.pt']['exact'],exact_final=snapshots['checkpoint.pt']['exact'],
                               exact_optimizer=all(z['fields']['optimizer'] for z in snapshots.values()),
                               exact_rng=all(z['fields']['rng'] for z in snapshots.values()),
                               exact_predictions=predictions[key]==predictions[arm],
                               exact_recorded_evaluation=b['recovery_losses']==ob['recovery_losses'] and b['panels']==ob['panels'] and b['probe_scores']==ob['probe_scores'])
            drift[arm]=dict(snapshots=snapshots,panels={k:dict(exact=fp[k]['prediction_sha256']==panels[k]['prediction_sha256'],
                historical_exact=fp[k]['exact'],current_exact=panels[k]['exact'],historical_sha256=fp[k]['prediction_sha256'],
                current_sha256=panels[k]['prediction_sha256'],paired=changes(predictions[key][k],predictions[arm][k])) for k in held},
                old_recovery_losses=ob['recovery_losses'],current_recovery_losses=b['recovery_losses'])
    for arm in previous77.ARMS:
        folder=learn77/arm
        fm,_=previous77.init(arm)
        fm.load_state_dict(load_file(str(folder/'weights.safetensors')))
        fm.requires_grad_(False).eval()
        ob=v.read(folder/'benchmark.json')
        key='f77_'+arm
        fp,predictions[key]=v.score(fm,arm,held,ob['panels'])
        require(all(fp[k]['prediction_sha256']==h77['reports'][arm]['panels'][k]['prediction_sha256'] for k in held),'F77 frozen predictions')
        frozen[key]=dict(panels=fp,structural=v.role_probe(fm,arm,probe,local,ob['probe_scores']))
    best=dict(h77['prior_panel_best'])
    require(set(best)==set(held),'historical coverage')
    # Independently audited research highs, not operational admission.
    for k in held:
        best[k]=max(best[k],*(r['panels'][k]['exact'] for r in h77['reports'].values()))
    for name,r in {**reports,**frozen}.items():
        for key,field,count in (('snli/fresh76_dev','fresh76_triplets',120),('snli/fresh73_dev','fresh73_triplets',120),('snli/contrast_dev','historical_triplets',180)):
            r[field]=v.triplet_scores(predictions[name][key])
            triplet_check(r[field],count,r['panels'][key]['exact'])
        for k,q in r['panels'].items():
            require(matrix(q['confusion'],2 if k.startswith(('paws','hans')) else 3)==(q['count'],q['exact']) and 0<=q['max_delta']<=2e-5,'panel integrity')
        r['historical_nonregression']=all(r['panels'][k]['exact']>=b for k,b in best.items())
    paired={}
    effects={}
    for suffix in ('a','b'):
        a,b='context_control_'+suffix,'context_blend_'+suffix
        for first in (a,'f76_'+a,'f77_context_evidence_'+suffix):
            paired[first+' to '+b]={k:changes(predictions[first][k],predictions[b][k]) for k in held}
        effects[suffix]={k:reports[b]['panels'][k]['exact']-reports[a]['panels'][k]['exact'] for k in held}
    exact=len(controls)==2 and all(all(z.values()) for z in controls.values())
    result=dict(scope=scope,hashes=hashes,ledger=ledger,exposure=exposure,reports=reports,frozen=frozen,
                controls=controls,control_drift=drift,control_reproduction=exact,paired=paired,effects=effects,
                prior_panel_best=best,qualification=history['qualification'],qualification_passed=False,
                disposition='REJECTED_CONTROL_DRIFT' if not exact else 'RESEARCH_ONLY',
                optimizer_updates=0,budget_available_positions=0,charged_positions=49152000,
                primary_updates=23920,replay_updates=80,training_admission=0,final_evaluation_admission=0,promotion=False)
    pathlib.Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('F78_INTEGRITY_PASS',len(reports),len(frozen),len(held),'strict reproduction',exact,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='gate':
        gate(v.read(pathlib.Path(sys.argv[2])))
        print('F78_STRICT_CONTROL_PASS')
    else:
        run(*sys.argv[1:])
