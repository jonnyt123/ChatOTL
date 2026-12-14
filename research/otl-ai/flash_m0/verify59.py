"""Independent F59 frozen binary/exposure audit. No optimizer updates."""
import collections,hashlib,json,pathlib,random,sys
import torch
from safetensors.torch import load_file
from model import canonical,collate,Tokenizer,EOS,equal,require
from learn59 import fixtures,STEPS,REPLAY,load,init,evaluate,scope,PARENT
from learn58 import fixtures58,score as score58
from ledger54 import filehash
def main(parent,root,out):
    parent=pathlib.Path(parent);root=pathlib.Path(root);out=pathlib.Path(out)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    require(filehash(parent)==PARENT,'parent hash')
    hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);n=n.removeprefix('./')
        require(not pathlib.Path(n).is_absolute() and '..' not in pathlib.Path(n).parts and n not in hashes,'manifest path')
        require(filehash(root/n)==h,'checksum mismatch');hashes[n]=h
    files={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}-{'SHA256SUMS'}
    require(set(hashes)==files,'manifest coverage')
    rows=fixtures();train=[r for r in rows if r['split']=='train'];rng=random.Random(59003)
    counts=collections.Counter();tail=collections.Counter()
    for i in range(STEPS):
        x,y=collate([rng.choice(train) for _ in range(8)],Tokenizer(),256)
        c=dict(positions=x.numel(),targets=int(y.ne(-100).sum()),eos=int(y.eq(EOS).sum()));counts.update(c)
        if i>=STEPS-REPLAY:tail.update(c)
    reports={}
    for mode in ('frozen','continue','fresh'):
        p=root/mode;d=json.loads((p/'benchmark.json').read_text());require(d['fixture_sha256']==scope() and (p/'fixtures.json').read_bytes()==canonical(rows),'fixture mismatch')
        if mode=='frozen':
            m,o,r=init('continue',parent);require(d['primary_updates']==d['replay_updates']==0,'frozen updates')
        else:
            require(d['primary_updates']==STEPS and d['replay_updates']==REPLAY and d['primary']==dict(counts) and d['replay']==dict(tail) and d['recovery_bit_exact'] is True,'exposure or recovery')
            m,o,r=load(p/'checkpoint.pt',STEPS,mode,parent);require(r.getstate()==rng.getstate(),'sampler')
            require(equal(load_file(str(p/'weights.safetensors')),m.state_dict()),'binary mismatch')
            states=o.state_dict()['state'];require(len(states)==len(list(m.parameters())),'optimizer count')
            for state in states.values():
                require(int(state['step'])==STEPS+(400 if mode=='continue' else 0),'optimizer step')
                require(all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v)),'optimizer finite')
        require(all(torch.isfinite(v).all() for v in m.state_dict().values()),'weights finite')
        fresh=evaluate(m)
        for k,v in fresh.items():
            require(v['cases']==d['scores'][k]['cases'] and abs(v['nll']-d['scores'][k]['nll'])<=1e-6,'score mismatch')
        old=score58(m,[x for x in fixtures58() if x['split']=='holdout'])
        require(old['cases']==d['f58']['cases'],'archived regression mismatch')
        reports[mode]=dict(weights=len(m.state_dict()),optimizer_states=len(o.state_dict()['state']),scores={k:{a:b for a,b in v.items() if a!='cases'} for k,v in fresh.items()},archived_exact=old['exact'])
    ledger=json.loads((root/'ledger.json').read_text())
    require(ledger['actual_updates']==2*(STEPS+REPLAY) and ledger['actual_positions']==2*(counts['positions']+tail['positions']),'ledger totals')
    report=dict(scope='independent frozen synthetic checkpoint audit',verified_hashes=len(hashes),primary=dict(counts),replay=dict(tail),reports=reports,all_case_outcomes_reproduced=True,training_admission=0,optimizer_updates=0)
    out.write_text(json.dumps(report,indent=2)+'\n');print('FLASH59_AUDIT',json.dumps(report),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
