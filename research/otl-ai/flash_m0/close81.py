"""Local closure against retained fit and read-only replay trees."""
from pathlib import Path
import json
import hashlib
import sys
import audit81 as audit
from audit81 import require
import stress81


def files(root,source):
    manifest = {}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,name = line.split()
        require(name==Path(name).name and name not in manifest,'path')
        raw = (root/name).read_bytes()
        require(h==hashlib.sha256(raw).hexdigest(),'digest')
        manifest[name] = h
    require(set(manifest)=={p.name for p in root.iterdir()}-{'SHA256SUMS'},'coverage')
    require((root/'source.txt').read_text().strip()==source,'source')
    return manifest


def close(root,legacy):
    fit,replay = root/'fit-output',root/'replay-output'
    out = audit.audit(fit,legacy)
    out['fit_files'] = files(fit,'be6cee0cdf4b54bf51c1e14d21367d2a07329bb8')
    out['replay_files'] = files(replay,'cfd8e67fd511a75cbce55be7eb9d1707cb035389')
    data = json.loads((replay/'results.json').read_bytes())
    require(data['optimizer_updates']==0 and data['promotion'] is False,'read only')
    models = {'hidden_a','hidden_b','combined_a','combined_b'}
    require(set(data['predictions'])==models|{'alignment_knn'},'model coverage')
    require({k+'.safetensors' for k in models}<=set(out['fit_files']),'coefficients')
    rows = stress81.build()
    audit.validate(rows)
    for style in ('predicate','modifier'):
        part = [r for r in rows if r['style']==style]
        out['results'][style] = {}
        for model,values in data['predictions'].items():
            selected = [y for r,y in zip(rows,values,strict=True) if r['style']==style]
            summary = audit.stats(part,selected)
            require(summary['flips']==0 and summary['n']==1536,'stress scope')
            out['results'][style][model] = summary
    return out


if __name__=='__main__':
    print(json.dumps(close(*map(Path,sys.argv[1:])),indent=2))
