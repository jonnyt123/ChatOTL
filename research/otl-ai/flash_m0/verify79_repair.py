"""Reconcile fresh CPU pairs against the signed-off pre-repair evidence.

Usage: python verify79_repair.py ROOT SOURCE ANCHOR_DIR ...
ROOT contains diagnostic-a, stages-a and all fresh anchor-* directories
extracted by commit ID. The caller verifies Git refs and CI identities.
"""
import json
import sys
from pathlib import Path

from audit79_anchor import INTEL, PROFILES, REFERENCE, digest, reconcile
from compare79_anchor import load, require, run, validate

MODE = 'expression_fp64'


def unchanged(before, after):
    require(before['trace'] == after['trace'], 'schedule changed')
    for key, x in before['cases'].items():
        y = after['cases'][key]
        for field in ('initial', 'inputs', 'rng_before', 'rng_after', 'gradients', 'loss'):
            require(x[field] == y[field], field + ' changed')
        require(x['candidates'][MODE] == y['candidates'][MODE], 'stored candidate changed')
        for name, stages in x['stages'][MODE].items():
            for field in ('first_moment', 'second_moment', 'decayed_weight'):
                require(stages[field] == y['stages'][MODE][name][field], field + ' changed')


def verify(root, source, names):
    require(names and len(set(names)) == len(names), 'duplicate or missing probe')
    old = root / 'stages-a'
    require(digest(old / 'cpu.txt') == INTEL['cpu'], 'anchor CPU')
    baseline = load(old)
    refs = {}
    for profile in PROFILES:
        file = profile + '.json'
        require(digest(old / file) == INTEL[profile], 'Intel hash')
        path = root / 'diagnostic-a' / file
        require(digest(path) == REFERENCE[profile], 'reference hash')
        refs[profile] = json.loads(path.read_bytes())
    results, groups = {}, {}
    for name in names:
        folder = root / name
        require((folder / 'execution-source.txt').read_text() == source + '\n', 'source mismatch')
        item = load(folder)
        vendor = item['vendor']
        require(vendor in ('GenuineIntel', 'AuthenticAMD'), 'unknown CPU')
        files = {f: digest(folder / f) for f in ('controlled.json', 'portable.json', 'cpu.txt', 'execution-source.txt')}
        identity = (vendor, files['controlled.json'], files['portable.json'])
        groups.setdefault(identity, (name, item))
        matches = {}
        for p in PROFILES:
            data = item['profiles'][p]
            validate(p, data)
            matches[p] = reconcile(data, refs[p])
        unchanged(baseline['profiles']['portable'], item['profiles']['portable'])
        results[name] = dict(vendor=vendor, model=item['model'], sha256=files, references=matches,
                             equivalent_to=groups[identity][0])
    pairs = []
    for left, a in groups.values():
        if a['vendor'] != 'GenuineIntel':
            continue
        for right, b in groups.values():
            if b['vendor'] != 'AuthenticAMD':
                continue
            probe = run(a, [b])['probes'][0]
            for p in PROFILES:
                x, y = (z['profiles'][p]['cases'] for z in (a, b))
                report = probe['profiles'][p]
                for field in ('loss', 'gradients', 'clip_norm', 'reference_norm'):
                    report[field + '_exact'] = sum(x[k][field] == y[k][field] for k in x)
                report['fp64_candidates_exact'] = sum(x[k]['candidates'][MODE] ==
                    y[k]['candidates'][MODE] for k in x)
                if p == 'portable' and probe['qualified']:
                    require(all(x[k]['stages'][MODE] == y[k]['stages'][MODE] for k in x)
                            and report['fp64_candidates_exact'] == report['loss_exact'] ==
                            report['gradients_exact'] == 36, 'independent pair check')
            pairs.append(dict(intel=left, amd=right, profiles=probe['profiles'], qualified=probe['qualified']))
    return dict(source=source, probes=results, distinct_profile_pairs=pairs,
                portable_extended_preflight_qualified=bool(pairs) and all(z['qualified'] for z in pairs),
                optimizer_updates=0, sustained_reproduction_qualified=False, promotion=False)


if __name__ == '__main__':
    root, source, *names = sys.argv[1:]
    print(json.dumps(verify(Path(root), source, names), indent=2, allow_nan=False))
