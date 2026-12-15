"""Exact sustained replication audit. No optimizer steps."""
import json
import pathlib
import sys
import torch
from safetensors.torch import load_file
from verify63_continuation import verify_manifest
from model import equal,require
import language76 as l
import pairs69 as p

def read(path):
    return json.loads(path.read_bytes())

def compare(a,b):
    a,b=map(pathlib.Path,(a,b))
    ha,hb=verify_manifest(a),verify_manifest(b)
    scope=read(a/'scope.json')
    require(scope==read(b/'scope.json') and scope['work']==l.WORK,'scope')
    sh=p.digest(scope)
    ledger=[]
    for root,replica in ((a,'a'),(b,'b')):
        require(read(root/'replica.json')==dict(replica=replica,scope=sh,optimizer_updates=11960,recovery_updates=40,positions=24576000),'replica identity')
        rows=read(root/'ledger.json')
        require([r['arm'] for r in rows]==list(l.ARMS),'arms')
        for r in rows:
            require((r['primary_updates'],r['replay_updates'],r['positions'],r['status'])==(5980,20,12288000,'complete') and 0<r['cpu']<=1800,'ledger')
            ledger.append(dict(r,replica=replica))
    require(sum(r['positions'] for r in ledger)==49152000 and sum(r['cpu'] for r in ledger)<=43200,'budget')
    results={}
    for arm in l.ARMS:
        x,y=a/arm,b/arm
        for file,step in [('resume.pt',5960),('checkpoint.pt',5980)]:
            u,v=[torch.load(z/file,map_location='cpu',weights_only=True) for z in (x,y)]
            require(u['step']==v['step']==step and u['scope']==v['scope']==sh and u['arm']==v['arm']==arm,'snapshot')
            require(equal(u,v),'cross-runner exact checkpoint, optimizer and RNG equality')
            require(len(u['model'])==len(u['optimizer']['state'])==13,'tensor coverage')
            require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in u['model'].values()),'FP32')
            require(all(st['step'].item()==step and all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in st.values()) for st in u['optimizer']['state'].values()),'optimizer')
        wx,wy=[load_file(str(z/'weights.safetensors')) for z in (x,y)]
        require(equal(wx,wy) and equal(wx,u['model']),'weights')
        require((x/'trace.json').read_bytes()==(y/'trace.json').read_bytes(),'trace')
        reports=[read(z/'benchmark.json') for z in (x,y)]
        for z in reports:
            require(z['parameters']==329977 and z['recovery_bit_exact'] is True and z['recovery_losses'][0]==z['recovery_losses'][1] and len(z['recovery_losses'][0])==20,'recovery')
        require(reports[0]['recovery_losses']==reports[1]['recovery_losses'],'loss equality')
        require(reports[0]['panels']==reports[1]['panels'] and reports[0]['probe_scores']==reports[1]['probe_scores'],'prediction and structural equality')
        results[arm]=dict(panels=reports[0]['panels'],probe_scores=reports[0]['probe_scores'],tensors=13,optimizer_states=13,
                          exact_resume=True,exact_final=True,exact_rng=True,exact_recovery=True)
    return dict(scope=scope,hashes={'a':ha,'b':hb},ledger=ledger,results=results,replication_passed=True,
                optimizer_updates=0,training_admission=0,final_evaluation_admission=0,promotion=False)
if __name__=='__main__':
    print(json.dumps(compare(*sys.argv[1:]),indent=2,allow_nan=False))
