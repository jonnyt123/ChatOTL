"""F76 independent inference and historical comparison; strictly read-only."""
import json
import pathlib
import sys
import torch
from safetensors.torch import load_file
from model import require
import language76 as l
import language74 as old74
import language75 as old75
import verify75 as v
import compare76
import pairs69 as p
from analyze74 import triplet_check
from analyze72 import matrix
from compare69 import changes

def run(*args):
    *source,pin,replica_a,replica_b,replication,oldroot,parent,out=args
    l.controlled()
    roots=[pathlib.Path(replica_a),pathlib.Path(replica_b)]
    replication=pathlib.Path(replication)
    check=compare76.compare(*roots)
    require(check==v.read(replication),'independent exact replication')
    held,probe,schedules,scope=l.inputs(source,pin)
    require(check['scope']==scope,'reconstructed scope')
    local=v.read(pathlib.Path(source[-3])/'local.json')
    v.check_sources(v.read(pathlib.Path(source[-5])/'local.json'),local['exercises'],local['probe'])
    history=v.read(pathlib.Path(parent))
    require(history['promotion'] is False and history['budget']['available_positions']==0,'historical closure')
    prior_best={k:max(history['comparison']['prior_panel_best'][k],*(r['panels'][k]['exact'] for r in history['reports'].values())) for k in history['comparison']['prior_panel_best']}
    require(len(prior_best)==11 and set(held)==set(prior_best)|{l.panel.KEY},'historical panel coverage')
    reports={}
    predictions={}
    exposure=None
    for root,replica in zip(roots,('a','b'),strict=True):
        for arm in l.ARMS:
            name=replica+'_'+arm
            folder=root/arm
            b=v.read(folder/'benchmark.json')
            trace=v.exposures(v.read(folder/'trace.json'),schedules['bind'],v.read(root/'manifest.json'),'bind')
            require(exposure is None or trace==exposure,'exposure equality')
            exposure=trace
            v.state(folder,arm,p.digest(scope),False)
            m,n=v.state(folder,arm,p.digest(scope),True)
            panels,predictions[name]=v.score(m,arm,held,b['panels'])
            reports[name]=dict(panels=panels,tensors=len(m.state_dict()),optimizer_states=n,
                               structural=v.role_probe(m,arm,probe,local,b['probe_scores']),
                               binary_diagnostics=v.binary_panels(m,arm,held))
    # Frozen historical checkpoints are re-evaluated without optimizer steps.
    # Check exact historical predictions using their stored hashes, preserving
    # the old historical score rather than replacing it with the new profile.
    frozen={}
    oldroot=pathlib.Path(oldroot)
    for model,foundation in ((old74,74),(old75,75)):
        root=oldroot/('foundation'+str(foundation))/'learning-output'
        original=v.read(oldroot/('foundation'+str(foundation))/('audit-output' if foundation==74 else 'forensic-output')/'audit.json')
        require(v.verify_manifest(root)==original['hashes'],'frozen file integrity')
        for arm in model.ARMS:
            name='f'+str(foundation)+'_'+arm
            m,_=model.init(arm)
            m.load_state_dict(load_file(str(root/arm/'weights.safetensors')))
            m.requires_grad_(False).eval()
            old_b=v.read(root/arm/'benchmark.json')
            expected=dict(old_b['panels'])
            expected.update(l.l.old.evaluate(m,arm,{l.panel.KEY:held[l.panel.KEY]}))
            panels,predictions[name]=v.score(m,arm,held,expected)
            require(all(panels[k]['prediction_sha256']==original['reports'][arm]['panels'][k]['prediction_sha256'] for k in prior_best),'frozen historical prediction drift')
            frozen[name]=dict(panels=panels,structural=v.role_probe(m,arm,probe,local),
                              qualified_historical_reference=foundation==74)
    for name,r in {**reports,**frozen}.items():
        r['fresh76_triplets']=v.triplet_scores(predictions[name][l.panel.KEY])
        r['fresh73_triplets']=v.triplet_scores(predictions[name][l.l.FRESH])
        r['historical_triplets']=v.triplet_scores(predictions[name]['snli/contrast_dev'])
        for key,panel in r['panels'].items():
            n=2 if key.startswith(('paws','hans')) else 3
            require(matrix(panel['confusion'],n)==(panel['count'],panel['exact']) and 0<=panel['max_delta']<=2e-5,'panel precision and counts')
        triplet_check(r['fresh76_triplets'],120,r['panels'][l.panel.KEY]['exact'])
        r['historical_nonregression']=all(r['panels'][k]['exact']>=b for k,b in prior_best.items())
    for arm in l.ARMS:
        require(predictions['a_'+arm]==predictions['b_'+arm],'independent prediction replication')
    paired={}
    for arm in l.ARMS:
        name='a_'+arm
        for old in ('f74_'+arm,'f75_'+arm):
            paired[old+' to '+name]={k:changes(predictions[old][k],predictions[name][k]) for k in held}
    result=dict(scope=scope,replication_passed=True,hashes=check['hashes'],ledger=check['ledger'],
                reports=reports,frozen=frozen,exposure=exposure,paired=paired,prior_panel_best=prior_best,
                qualification=history['qualification'],optimizer_updates=0,budget_available_positions=0,
                original_failed_updates=0,original_cpu_conservative_charge=14400,
                recovery_cpu_process_cap=14400,combined_cpu_process_cap=28800,
                charged_positions=49152000,primary_updates=23920,replay_updates=80,
                training_admission=0,final_evaluation_admission=0,promotion=False)
    pathlib.Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('F76_INDEPENDENT_CLOSURE_PASS',len(reports),len(frozen),len(held),flush=True)
if __name__=='__main__':
    run(*sys.argv[1:])
