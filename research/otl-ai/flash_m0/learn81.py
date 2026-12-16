"""Finite kernel ridge experiment on frozen Flash features. No gradient updates."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file,save_file
from evaluate80 import setup,net,WEIGHTS
import panel80
import panel81 as p

WIDTH = 12
REG = 0.1


def tokenize(pair):
    return [s.lower().rstrip('.').split() for s in pair]


def vocabulary(keys):
    counts = Counter(t for pair in keys for side in tokenize(pair) for t in side)
    return sorted(t for t,n in counts.items() if n>=len(keys)//3)


def align(keys,vocab):
    # Generic token equality and positions of frequent training tokens only.
    out = torch.zeros(len(keys),WIDTH*WIDTH+2*WIDTH*len(vocab))
    index = {t:i for i,t in enumerate(vocab)}
    for n,key in enumerate(keys):
        a,b = tokenize(key)
        if max(len(a),len(b))>WIDTH:
            raise ValueError('alignment width')
        for i,t in enumerate(a):
            for j,u in enumerate(b):
                if t==u:
                    out[n,i*WIDTH+j]=1
        for side,words in enumerate((a,b)):
            for i,t in enumerate(words):
                if t in index:
                    out[n,WIDTH**2+(side*WIDTH+i)*len(vocab)+index[t]]=1
    return out.double()


def hidden(model,keys):
    features,logits = [],[]
    handle = model.shared.register_forward_hook(lambda m,x,z: features.append(z.clone()))
    try:
        for i in range(0,len(keys),64):
            x = net.batch([dict(a=a,b=b) for a,b in keys[i:i+64]],True)[0]
            logits.append(model(*x)[0])
    finally:
        handle.remove()
    return torch.cat(features).double(),torch.cat(logits).double()


def kernel(a,b,scale):
    return torch.exp(-torch.cdist(a,b).square()/scale)


def classify(train,queries,labels):
    # Solve (K + lambda I) alpha = Y once. One vote per unique training pair.
    scale = float(2*train.var(0,unbiased=False).sum())
    if not 0<scale<float('inf'):
        raise ValueError('feature variance')
    gram = kernel(train,train,scale)
    gram.diagonal().add_(REG)
    target = torch.nn.functional.one_hot(labels,3).double()
    alpha = torch.cholesky_solve(target,torch.linalg.cholesky(gram))
    if (gram@alpha-target).abs().max()>1e-8:
        raise ValueError('solver residual')
    scores = torch.cat([kernel(x,train,scale)@alpha for x in queries.split(512)])
    return scores,dict(alpha=alpha.contiguous(),scale=torch.tensor(scale,dtype=torch.double),train=train.contiguous())


def aggregate(scores):
    # A clause can establish entailment or contradiction. Pool evidence
    # relative to neutral symmetrically, without labels or syntax rules.
    margins = scores-scores[:,:,1:2]
    if not torch.isfinite(margins).all():
        raise ValueError('nonfinite')
    return margins.amax(1).argmax(1).tolist()


@torch.inference_mode()
def run(root,out):
    setup('portable')
    train = p.fit()
    panels = {'fresh':p.fresh(),'legacy':panel80.build()}
    p.verify(train,*panels.values())
    keys = [(r['a'],r['b']) for r in train]
    labels = torch.tensor([r['label'] for r in train])
    rows = sum(panels.values(),[])
    whole = [(r['a'],r['b']) for r in rows]
    pairs = [(s+'.',b) for a,b in whole for s in a[:-1].split('. ')]
    unique = list(dict.fromkeys(pairs))
    idx = {k:i for i,k in enumerate(unique)}
    take = torch.tensor([idx[k] for k in pairs]).view(len(rows),2)
    vocab = vocabulary(keys)
    alignment = align(keys+unique,vocab)
    count = len(train)
    report = dict(fit_count=count,fit_digest=panel80.digest(train),vocabulary=vocab,
                  panel_hashes={k:panel80.digest(v) for k,v in panels.items()},
                  optimizer_updates=0,closed_form_fits=0,weights=WEIGHTS,predictions={},promotion=False)
    def record(name,values):
        cut = len(panels['fresh'])
        report['predictions'][name] = {'fresh':values[:cut],'legacy':values[cut:]}
        print(name,[p.metrics(rs,report['predictions'][name][k]) for k,rs in panels.items()],flush=True)
    def solve(name,x):
        scores,state = classify(x[:count],x[count:],labels)
        save_file(state,str(out/(name+'.safetensors')))
        restored = load_file(str(out/(name+'.safetensors')))
        if any(not torch.equal(restored[k],v) for k,v in state.items()):
            raise ValueError('coefficient round trip')
        record(name,aggregate(scores[take]))
        report['closed_form_fits']+=1
    # Failed alignment solve consumed one allocation. Use a nonparametric
    # control with equal votes for all tied nearest examples, no refit.
    target = torch.nn.functional.one_hot(labels,3).double()
    votes = []
    for x in alignment[count:].split(512):
        d = torch.cdist(x,alignment[:count]).square().round()
        mask = (d==d.amin(1,keepdim=True)).double()
        votes.append(mask@target/mask.sum(1,keepdim=True))
    record('alignment_knn',aggregate(torch.cat(votes)[take]))
    for seed,h in WEIGHTS.items():
        f = root/('context_control_'+seed)/'weights.safetensors'
        if hashlib.sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError('checkpoint')
        model = net.BindingNet().requires_grad_(False).eval()
        model.load_state_dict(load_file(str(f)),strict=True)
        features,logits = hidden(model,keys+unique)
        _,base = hidden(model,whole)
        record('whole_'+seed,base.argmax(1).tolist())
        record('clause_'+seed,aggregate(logits[count:][take]))
        solve('hidden_'+seed,features)
        ratio = (alignment[:count].var(0).sum()/features[:count].var(0).sum()).sqrt()
        report['ratio_'+seed]=float(ratio)
        solve('combined_'+seed,torch.cat((alignment,features*ratio),1))
    report['failed_prior_fits']=1
    (out/'results.json').write_text(json.dumps(report,allow_nan=False)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
