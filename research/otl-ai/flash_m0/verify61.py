"""Independent F61 binary, exposure and prediction audit; no optimizer updates."""
import collections,json,pathlib,random,sys,tempfile
import torch
from safetensors.torch import load_file
import primitive61 as p
import copy60 as old
from run61 import inference,baseline
from model import canonical,equal,require
from ledger54 import filehash
def main(parent,root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);root=pathlib.Path(root);hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);n=n.removeprefix('./');require(not pathlib.Path(n).is_absolute() and '..' not in pathlib.Path(n).parts and n not in hashes,'manifest path');require(filehash(root/n)==h,'hash mismatch');hashes[n]=h
    require(set(hashes)=={str(x.relative_to(root)) for x in root.rglob('*') if x.is_file()}-{'SHA256SUMS'},'manifest coverage')
    reports={}
    for arm in p.ARMS:
        d=json.loads((root/arm/'benchmark.json').read_text());data=p.train_rows(arm)
        require(d['scope']==p.scope(arm) and (root/arm/'fixtures.json').read_bytes()==canonical(p.router_rows() if arm=='router' else p.rows()),'fixture scope')
        r=random.Random(61003);counts=collections.Counter();tail=collections.Counter()
        for i in range(p.STEPS):
            selected=[r.choice(data) for _ in range(8)]
            if arm=='router':
                x,y=p.rbatch(selected);c=dict(positions=x.numel(),targets=y.numel(),eos=0)
            else:
                x,l,prev,y=old.batch(selected);c=dict(positions=x.numel()+len(l)*p.N+prev.numel(),targets=int(y.ne(-100).sum()),eos=int(y.eq(p.END).sum()))
            counts.update(c)
            if i>=p.STEPS-p.REPLAY:tail.update(c)
        require(d['primary']==dict(counts) and d['replay']==dict(tail) and d['recovery_bit_exact'],'exposure/recovery')
        m,o,s=p.restore(root/arm/'checkpoint.pt',arm);require(s.getstate()==r.getstate(),'sampler')
        require(equal(load_file(str(root/arm/'weights.safetensors')),m.state_dict()),'binary parity')
        require(all(torch.isfinite(v).all() for v in m.state_dict().values()),'finite')
        states=o.state_dict()['state'];require(len(states)==len(list(m.parameters())),'optimizer states')
        for st in states.values():
            require(int(st['step'])==p.STEPS,'step')
            require(all(torch.isfinite(v).all() for v in st.values() if torch.is_tensor(v)),'finite optimizer')
        scores=p.evaluate(m,arm);require(scores==d['scores'],'predictions')
        panels=scores if arm=='router' else {mode+'/'+k:v for mode,ps in scores.items() for k,v in ps.items()}
        reports[arm]=dict(parameters=sum(x.numel() for x in m.parameters()),weight_tensors=len(m.state_dict()),optimizer_states=len(states),primary=dict(counts),replay=dict(tail),reproduced_cases=sum(v['count'] for v in panels.values()),scores={k:{a:b for a,b in v.items() if a!='cases'} for k,v in panels.items()})
    with tempfile.TemporaryDirectory() as td:
        a=pathlib.Path(td);baseline(parent,a/'baseline')
        require(json.loads((a/'baseline/benchmark.json').read_text())==json.loads((root/'baseline/benchmark.json').read_text()),'baseline predictions')
        inference(root,a/'inference');fresh=json.loads((a/'inference/benchmark.json').read_text())['reports'];prior=json.loads((root/'inference/benchmark.json').read_text())['reports']
        for arm,v in fresh.items():
            require(v['routed']==prior[arm]['routed'] and v['composition']==prior[arm]['composition'],'routed predictions')
            for k in ('decisions','argmax','greedy_matches','count'):require(v['cache'][k]==prior[arm]['cache'][k],'cache prediction parity')
            for c in (v['cache'],prior[arm]['cache']):
                require(c['pass_gate']==(c['decisions']==c['argmax'] and c['greedy_matches']==c['count'] and c['max_delta']<=2e-5),'cache gate calculation')
            reports[arm]['cache_cross_runner']=dict(original=prior[arm]['cache'],audit=v['cache'],both_pass=prior[arm]['cache']['pass_gate'] and v['cache']['pass_gate'])
    ledger=json.loads((root/'ledger.json').read_text());require(ledger['actual_updates']==len(p.ARMS)*(p.STEPS+p.REPLAY) and ledger['actual_positions']==sum(v['primary']['positions']+v['replay']['positions'] for v in reports.values()),'ledger totals')
    result=dict(scope='independent synthetic binary audit; zero training',verified_hashes=len(hashes),reports=reports,all_predictions_reproduced=True,baseline_reexecuted=True,routed_reexecuted=True,training_admission=0)
    pathlib.Path(out).write_text(json.dumps(result,indent=2)+'\n');print('FLASH61_AUDIT',json.dumps({k:v for k,v in result.items() if k!='reports'}),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
