"""Explicit append-only row migration. No assumptions about checkpoint tensor names."""
import torch
from safetensors.torch import load_file, save_file
from safetensors import safe_open
from pathlib import Path
import argparse, json, os

def migrate(tensors, old_vocab, new_vocab, parameter_rows, moment_rows, decompositions):
    n=len(old_vocab); m=len(new_vocab)
    if n!=772 or m!=1028 or new_vocab[:n]!=old_vocab or len(set(new_vocab))!=m: raise ValueError('not the required append-only vocabulary')
    if not parameter_rows or not moment_rows or set(parameter_rows)&set(moment_rows): raise ValueError('explicit parameter and optimizer row names required')
    if len(decompositions)!=m-n: raise ValueError('one decomposition per new token required')
    for i,parts in enumerate(decompositions):
        if not parts or any(type(k)!=int or not 0<=k<n for k in parts): raise ValueError('invalid base IDs')
        if b''.join(bytes.fromhex(old_vocab[k]) for k in parts)!=bytes.fromhex(new_vocab[n+i]): raise ValueError('decomposition does not reconstruct token bytes')
    out=dict(tensors)
    for name in list(parameter_rows)+list(moment_rows):
        t=tensors[name]
        if t.ndim<1 or t.shape[0]!=n or not t.is_floating_point() or not torch.isfinite(t).all(): raise ValueError('invalid row tensor: '+name)
        if name in parameter_rows:
            extension=torch.stack([t[ids].mean(0) for ids in decompositions])
        else: extension=t.new_zeros((m-n,*t.shape[1:]))
        out[name]=torch.cat((t,extension),0)
    # Fail closed if any vocabulary-shaped row or column has no explicit migration.
    for name,t in tensors.items():
        if name not in parameter_rows and name not in moment_rows and n in t.shape: raise ValueError('unclassified vocabulary-shaped tensor: '+name)
        if name in parameter_rows or name in moment_rows:
            if n in t.shape[1:]: raise ValueError('multi-axis vocabulary tensor unsupported: '+name)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('checkpoint');p.add_argument('spec');p.add_argument('output');a=p.parse_args()
    src=Path(a.checkpoint); dst=Path(a.output); tmp=dst.with_name(dst.name+'.partial')
    if dst.exists() or tmp.exists() or src.resolve()==dst.resolve(): raise ValueError('never overwrite checkpoint')
    spec=json.loads(Path(a.spec).read_text())
    with safe_open(str(src),framework='pt',device='cpu') as f: metadata=f.metadata() or {}
    # Metadata that encodes tokenizer/config identity needs a caller-reviewed replacement.
    if spec.get('expected_metadata')!=metadata or not isinstance(spec.get('new_metadata'),dict): raise ValueError('checkpoint metadata must be explicitly reviewed')
    out=migrate(load_file(str(src)),**spec['migration'])
    try:
        save_file(out,str(tmp),metadata=spec['new_metadata']); recovered=load_file(str(tmp))
        if set(recovered)!=set(out) or any(not torch.equal(recovered[k],v) for k,v in out.items()): raise RuntimeError('checkpoint verification failed')
        os.link(tmp,dst)
    finally: tmp.unlink(missing_ok=True)
if __name__=='__main__': main()
