"""Independent frozen synthetic checkpoint audit; no optimizer steps.
Recompute fixture and training exposure accounting, score retained binary,
verify optimizer moments and compare all prior per-item outcomes.
"""
import collections,hashlib,json,pathlib,random,sys
import torch
from safetensors.torch import load_file
from learn58 import fixtures58,restore,score,STEPS
from model import canonical,collate,Tokenizer,EOS,equal,require
from ledger54 import filehash
def audit(root,out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    root=pathlib.Path(root);out=pathlib.Path(out)
    names={'benchmark.json','fixtures.json','synthetic-step400.pt','synthetic-fp32.safetensors','execution-source.txt'}
    expected={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);require(n in names and n not in expected,'unexpected manifest member');expected[n]=h
        require(filehash(root/n)==h,'retained checksum mismatch')
    require(set(expected)==names,'missing evidence')
    rows=fixtures58();require((root/'fixtures.json').read_bytes()==canonical(rows),'fixture bytes')
    report=json.loads((root/'benchmark.json').read_text());require(report['fixture_sha256']==hashlib.sha256(canonical(rows)).hexdigest(),'fixture commitment')
    require(report['primary_updates']==400 and report['replay_updates']==20 and report['recovery_bit_exact'] is True,'training scope')
    train=[r for r in rows if r['split']=='train'];rng=random.Random(58002);counts=collections.Counter();tail=collections.Counter()
    for i in range(STEPS):
        x,y=collate([rng.choice(train) for _ in range(8)],Tokenizer(),256)
        c=dict(positions=x.numel(),targets=int(y.ne(-100).sum()),eos=int(y.eq(EOS).sum()))
        counts.update(c)
        if i>=380:tail.update(c)
    for k,v in counts.items():require(report['primary_'+k]==v,'primary exposure mismatch')
    for k,v in tail.items():require(report['replay_'+k]==v,'replay exposure mismatch')
    m,o,r=restore(root/'synthetic-step400.pt',400)
    require(r.getstate()==rng.getstate(),'sampler mismatch')
    weights=load_file(str(root/'synthetic-fp32.safetensors'));require(equal(weights,m.state_dict()),'weights mismatch')
    require(all(torch.isfinite(v).all() for v in weights.values()),'nonfinite weights')
    states=o.state_dict()['state'];require(len(states)==len(list(m.parameters())),'optimizer state count')
    for s in states.values():
        require(int(s['step'])==400,'optimizer step mismatch')
        require(all(torch.isfinite(v).all() for v in s.values() if torch.is_tensor(v)),'nonfinite optimizer')
    scores={}
    for split in ('train','validation','holdout'):
        fresh=score(m,[r for r in rows if r['split']==split]);old=report['scores'][split]
        require(fresh['cases']==old['cases'] and abs(fresh['nll']-old['nll'])<=1e-6,'retained score mismatch')
        scores[split]={k:v for k,v in fresh.items() if k!='cases'}
    result=dict(scope='independent binary and synthetic-score reproduction only',hashes=expected,weights_tensors=len(weights),
        optimizer_states=len(states),primary=dict(counts),replay=dict(tail),scores=scores,all_case_outcomes_reproduced=True,
        training_admission=0,final_evaluation_admission=0,optimizer_updates=0)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print('FLASH58_AUDIT',json.dumps(result),flush=True)
if __name__=='__main__':audit(*sys.argv[1:])
