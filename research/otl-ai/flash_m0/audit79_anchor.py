"""Offline verification of retained F79 evidence, without torch or training."""
import hashlib
import json
import sys
from pathlib import Path

from compare79_anchor import PROFILES, load, require, run

REFERENCE = {
    'controlled': 'f9e52c118b7e9cbbe8a38f15149d382e6be735accdbd96abadf8eb09e344cb5b',
    'portable': 'a11b0c2aea3147016756c8e2c713badc2d0b33b11296ea169c45038d8bb0d291',
}
INTEL = {
    'controlled': 'bc2153889670fb3318546636b1da035c7a842ba63d3f1ee1647bd71108f4bde9',
    'portable': 'c9f7f8c9815ebbd63fdc56e823ccc4eeb5db8117e0fd931ff6d67ffe81f4a230',
    'cpu': '3d9601a374bc3faf0c92865c7dfdd07f45e654ae6742304cea818ce3e5a7bdb4',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconcile(data, old):
    mode = 'expression_fp64' if data['profile'] == 'portable' else 'expression_fp32'
    require(data['trace'] == old['trace'] and data['profile'] == old['profile'], 'reference scope')
    matches = {}
    for key, expected in old['cases'].items():
        case = data['cases'][key]
        fields = ('inputs', 'initial', 'rng_before', 'rng_after', 'loss', 'gradients')
        matches[key] = (all(case[f] == expected[f] for f in fields)
                        and case['candidates'][mode] == expected['hypothetical_adamw'])
    require(matches == data['reference_matches'], 'incorrect historical flags')
    return sum(matches.values())


def audit(root, source, names):
    anchor = root / 'stages-a'
    require(names and len(set(names)) == len(names), 'distinct probes')
    references = {}
    for p in PROFILES:
        path = root / 'diagnostic-a' / (p + '.json')
        require(digest(path) == REFERENCE[p], 'historical hash')
        references[p] = json.loads(path.read_bytes())
        require(digest(anchor / (p + '.json')) == INTEL[p], 'anchor hash')
    require(digest(anchor / 'cpu.txt') == INTEL['cpu'], 'anchor CPU')
    baseline = load(anchor)
    probes = []
    for name in names:
        folder = root / name
        require((folder / 'execution-source.txt').read_text() == source + '\n', 'execution source')
        probes.append(load(folder))
    report = run(baseline, probes)
    for item in [baseline, *probes]:
        for p in PROFILES:
            reconcile(item['profiles'][p], references[p])
    for name, probe, result in zip(names, probes, report['probes'], strict=True):
        result['sha256'] = {f: digest(root / name / f) for f in
                            ('cpu.txt', 'controlled.json', 'portable.json', 'execution-source.txt')}
        for p in PROFILES:
            a = baseline['profiles'][p]['cases']
            b = probe['profiles'][p]['cases']
            for field in ('loss', 'gradients', 'clip_norm', 'candidates'):
                result['profiles'][p][field + '_exact'] = sum(a[k][field] == b[k][field] for k in a)
            exact = sum(a[k]['candidates']['expression_fp64'] ==
                        b[k]['candidates']['expression_fp64'] for k in a)
            result['profiles'][p]['fp64_candidates_exact'] = exact
            if p == 'portable' and result['qualified']:
                require(exact == 36 and all(a[k]['loss'] == b[k]['loss'] and
                        a[k]['gradients'] == b[k]['gradients'] for k in a), 'portable mismatch')
    return report


if __name__ == '__main__':
    root, source, *names = sys.argv[1:]
    print(json.dumps(audit(Path(root), source, names), indent=2, allow_nan=False))
