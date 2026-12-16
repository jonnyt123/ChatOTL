"""Independent read-only byte and loss audit for F79. No ML runtime required."""
import hashlib
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

from compare79_stages import require

SOURCE = '8c852c55d3c47f63bd3d6c915d605a268222ec3a'
RESERVATION = '52dd2fcaadc62647e1ffbb28c1dde3f335bc8bd2'
CLAIMS = ('e7a91532465347b65a3dd8f5513ca65430a034dd', '3f18f7dc1ba172d22bf5b7e38692d332fd5ab128')
ARMS = ('context_control_a', 'context_control_b')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest(root):
    lines = (root/'SHA256SUMS').read_text().splitlines()
    expected = {p.relative_to(root).as_posix(): sha(p.read_bytes()) for p in root.rglob('*')
                if p.is_file() and p != root/'SHA256SUMS'}
    require(len(lines) == len(expected), 'manifest size')
    require(set(lines) == {f'{h}  ./{k}' for k, h in expected.items()}, 'file hashes')
    return expected


def snapshot(path):
    with ZipFile(path) as z:
        # Ignore serialization identifiers. Compare pickle metadata and raw storages.
        values = {k.split('/', 1)[1]: sha(z.read(k)) for k in z.namelist()
                  if not k.endswith('/.data/serialization_id')}
    require('data.pkl' in values and sum(k.startswith('data/') for k in values) >= 53,
            'checkpoint storage coverage')
    return values


def losses(values):
    require(len(values) == 6000 and all(type(x) is float and math.isfinite(x) for x in values),
            'loss coverage')
    require(values[-40:-20] == values[-20:], 'replay losses')


def audit(a, b):
    roots = (a, b)
    cpu = 0
    hashes = []
    for root, slot, vendor, claim in zip(roots, 'ab', ('GenuineIntel', 'AuthenticAMD'), CLAIMS, strict=True):
        hashes.append(manifest(root))
        for name, expected in [('execution-source', SOURCE), ('claim', claim),
                               ('vendor', vendor), ('reservation', RESERVATION)]:
            require((root/(name+'.txt')).read_text().strip() == expected, name)
        require(any(line.startswith('Vendor ID:') and line.split()[-1] == vendor
                    for line in (root/'cpu.txt').read_text().splitlines()), 'lscpu')
        identity = json.loads((root/'replica.json').read_bytes())
        require(identity['replica'] == slot and identity['optimizer_updates'] == 11960 and
                identity['recovery_updates'] == 40 and identity['positions'] == 24576000, 'replica')
        rows = json.loads((root/'ledger.json').read_bytes())
        for row, arm in zip(rows, ARMS, strict=True):
            require(row == dict(arm=arm, primary_updates=5980, replay_updates=20, positions=12288000,
                                cpu=row['cpu'], status='complete') and 0 < row['cpu'] <= 1800, 'ledger')
            cpu += row['cpu']
    for file in ('scope.json', 'manifest.json'):
        require(hashes[0][file] == hashes[1][file], file)
    results = {}
    for arm in ARMS:
        x, y = a/arm, b/arm
        seq = [json.loads((p/'losses.json').read_bytes()) for p in (x,y)]
        for values in seq:
            losses(values)
        mismatch = [i+1 for i,(u,v) in enumerate(zip(*seq, strict=True)) if u != v]
        checks = {name: snapshot(x/name) == snapshot(y/name) for name in ('resume.pt','checkpoint.pt')}
        for name in ('weights.safetensors', 'trace.json', 'losses.json'):
            checks[name] = hashes[0][arm+'/'+name] == hashes[1][arm+'/'+name]
        reports = [json.loads((p/'benchmark.json').read_bytes()) for p in (x,y)]
        for report, values in zip(reports, seq, strict=True):
            require(report['promotion'] is False and report['recovery_bit_exact'] is True and
                    report['recovery_losses'] == [values[-20:]]*2, 'benchmark')
            del report['cpu']
        checks['benchmark'] = reports[0] == reports[1]
        results[arm] = dict(exact=checks, first_loss_mismatch=next(iter(mismatch), None),
                            mismatch_count=len(mismatch))
    return dict(arms=results, total_updates=24000, positions=49152000, arm_cpu_seconds=cpu,
                byte_audit_passed=all(all(z['exact'].values()) for z in results.values()),
                promotion=False)


def close(root):
    a, b = root/'replica-a', root/'replica-b'
    check = audit(a, b)
    output = root/'replication-output'
    raw = (output/'replication.json').read_bytes()
    require(sha(raw) == '4c6b9e22ead46e27a482d79f9118c0aeaf597b96958fc09dc16af7c06c8119ba'
            and (output/'execution-source.txt').read_text().strip() == SOURCE, 'comparison binding')
    report = json.loads(raw)
    require(report['hashes'] == {'a': manifest(a), 'b': manifest(b)}, 'CI evidence hashes')
    require(report['scope'] == json.loads((a/'scope.json').read_bytes()) and
            report['scope']['reservation'] == RESERVATION and
            report['scope']['seeds'] == dict(zip(ARMS, (73031, 73067))), 'scope')
    require(report['replication_passed'] is report['sustained_reproduction_qualified'] is True
            and report['exact_loss_pairs'] == 12000 and report['promotion'] is False
            and check['byte_audit_passed'], 'replication gate')
    for arm in ARMS:
        data = json.loads((a/arm/'benchmark.json').read_bytes())
        for field in ('panels', 'probe_scores'):
            require(report['results'][arm][field] == data[field], 'evaluation mismatch')
    return dict(source=SOURCE, reservation=RESERVATION, claims=CLAIMS, run=49763837394,
                intel=dict(job=153305276112, tests_passed=346, retained='5a32cea24f7074e73f4dd7ac8693dfab23387b5e'),
                amd=dict(job=153305276211, tests_passed=346, retained='39e5d46c65ae9afb52eef9cce819e0bd1b34882b'),
                comparison=dict(job=153314099842, retained='b1533edd76784f82ae342f8a87f8efe99038c0fd',
                                sha256=sha(raw), exact_loss_pairs=12000),
                independent=check, sustained_reproduction_qualified=True, promotion=False,
                budget=dict(primary=23920, replay=80, positions=49152000, available_positions=0,
                            additional_training_authorized=False))


if __name__ == '__main__':
    print(json.dumps(close(Path(sys.argv[1])), indent=2, allow_nan=False))
