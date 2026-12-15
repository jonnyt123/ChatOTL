"""Read-only F72 closure reconciliation; no training or promotion."""
import hashlib
import json
import math
import pathlib
import re
import sys

ARMS = ('lexical_control', 'context_control', 'lexical_margin', 'context_margin')
OLD = ('lexical_pair', 'context_pair', 'lexical_bind', 'context_bind')
PAIRS = (('lexical_control', 'lexical_margin'), ('context_control', 'context_margin'),
         ('lexical_margin', 'context_margin'), ('f71_context_bind', 'context_margin'),
         ('f71_context_pair', 'context_margin'))
PARENT = 'aaf851c621e8d2314fabccee350aba20c798e6da'
PARENT_AUDIT = 'e075ffa6c32f187faeaba3f126ca296f2405c49f09a2a07ffb14601b3da1dc1c'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(value, size=64):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{%d}' % size, value) is not None


def matrix(m, n):
    require(len(m) == n and all(len(row) == n for row in m), 'matrix dimensions')
    require(all(type(x) is int and x >= 0 for row in m for x in row), 'matrix counts')
    return sum(map(sum, m)), sum(m[i][i] for i in range(n))


def collapse(m):
    return m if len(m) == 2 else [[m[0][0], sum(m[0][1:])],
                                 [m[1][0]+m[2][0], sum(m[1][1:])+sum(m[2][1:])]]


def binary_check(d, panel):
    hist, mass = d['historical'], d['mass_diagnostic']
    require(hist == collapse(panel['confusion']), 'historical decision changed')
    require(matrix(hist, 2)[0] == matrix(mass, 2)[0] == d['count'] == panel['count'], 'binary count')
    require(all(sum(a) == sum(b) and a[0] >= b[0] for a, b in zip(hist, mass)), 'binary direction')
    require(d['disagreements'] == sum(a[0]-b[0] for a,b in zip(hist,mass)), 'binary disagreements')
    return dict(historical=hist, mass_diagnostic=mass, disagreements=d['disagreements'])


def pair_check(before, after, pairs):
    require(set(before) == set(after) == set(pairs), 'paired panel coverage')
    for k, labels in pairs.items():
        a, b = before[k]['confusion'], after[k]['confusion']
        require(set(labels) == {str(i) for i in range(len(a))}, 'paired label coverage')
        for i, (ra, rb) in enumerate(zip(a, b, strict=True)):
            q = labels[str(i)]
            fields = ('count', 'gained', 'lost', 'retained_correct', 'both_wrong')
            require(all(type(q[f]) is int and q[f] >= 0 for f in fields), 'paired counts')
            g, l, c, w = (q[f] for f in fields[1:])
            require(q['count'] == g+l+c+w == sum(ra) == sum(rb) and c+l == ra[i] and c+g == rb[i], 'paired accounting')


def analyze(a, parent):
    require(a['optimizer_updates'] == a['training_admission'] == 0 and a['promotion'] is False, 'audit disposition')
    require(sha(a['retained_commit'], 40) and len(a['hashes']) == 25 and all(sha(h) for h in a['hashes'].values()), 'immutable output')
    scope = a['scope']
    require(scope['schema'] == 'F72-evidence-margin-v1' and scope['parent'] == PARENT and scope['parent_audit'] == PARENT_AUDIT, 'parent binding')
    require(scope['manifest'] == parent['corpus']['manifest_sha256'] == a['hashes']['manifest.json'], 'corpus binding')
    require(scope['route_updates'] == scope['training_admission'] == scope['final_evaluation_admission'] == 0 and scope['promotion'] is False, 'scope disposition')
    work = scope['work']
    require(work == dict(arms=list(ARMS), primary=23920, replay=80, positions=49152000, positions_per_update=2048, cpu_cap_seconds=43200), 'scope budget')
    require(sorted(r['arm'] for r in a['ledger']) == sorted(ARMS), 'ledger arms')
    for r in a['ledger']:
        require((r['primary_updates'],r['replay_updates'],r['positions'],r['status']) == (5980,20,12288000,'complete') and 0 < r['cpu'] <= 1800, 'ledger limits')
    cpu = sum(r['cpu'] for r in a['ledger'])
    require(cpu <= work['cpu_cap_seconds'], 'CPU budget')
    require(a['exposure'] == parent['audit']['exposure_by_mode']['bind'], 'matched historical exposure')
    current, frozen = a['reports'], a['frozen71']
    require(set(current) == set(ARMS) and set(frozen) == set(OLD), 'report arms')
    prior = parent['reports']
    keys = set(prior['context_bind']['panels'])
    best = {k:max(parent['comparison']['prior_panel_best'][k], *(r['panels'][k]['exact'] for r in prior.values())) for k in keys}
    result = {}
    for name,r in {**current, **{'f71_'+k:v for k,v in frozen.items()}}.items():
        panels = r['panels']
        require(set(panels) == keys and set(r['binary_diagnostics']) == {k for k in keys if not k.startswith('paws')}, 'panel coverage')
        for k,p in panels.items():
            n = 2 if k.startswith(('paws','hans')) else 3
            require(matrix(p['confusion'],n) == (p['count'],p['exact']) and p['count'] == prior['context_bind']['panels'][k]['count'], 'panel totals')
            require(sha(p['prediction_sha256']) and math.isfinite(p['nll']) and p['nll'] >= 0 and 0 <= p['max_delta'] <= 2e-5, 'panel precision')
            if name.startswith('f71_'):
                old = prior[name[4:]]['panels'][k]
                require(p['prediction_sha256'] == old['prediction_sha256'] and p['confusion'] == old['confusion'], 'frozen prediction drift')
        binary = {k:binary_check(d,panels[k]) for k,d in r['binary_diagnostics'].items()}
        role = r['structural']['groups']['all']
        require(role['count'] == 160 and role['preferred']+role['tied']+role['inverted'] == 160 and 0 <= role['both_binary_correct'] <= 160, 'role totals')
        if name.startswith('lexical'):
            require(role['tied'] == 160, 'lexical order leak')
        if name in current:
            require(r['parameters'] == 329977 and r['tensors'] == r['optimizer_states'] == 13 and 0 <= r['structural']['max_delta'] <= 2e-5, 'checkpoint coverage')
        scores = {k:p['exact'] for k,p in panels.items()}
        delta = {k:scores[k]-best[k] for k in keys}
        h = panels['hans/test']
        result[name] = dict(scores=scores, delta_vs_prior_panel_best=delta,
                            all_panels_nonregressing=all(x>=0 for x in delta.values()),
                            nli_correct=sum(scores[k] for k in ('snli/test','mnli/validation_matched','mnli/validation_mismatched')),
                            hans_entailment=h['confusion'][0][0], hans_nonentailment=h['confusion'][1][1],
                            argument_swaps=h['diagnostics'].get('swapped_definite_arguments/1',[0,0]),
                            role=role, triplets=r['triplets'], binary_diagnostics=binary)
    reports = {**current, **{'f71_'+k:v for k,v in frozen.items()}}
    require(set(a['paired']) == {x+' to '+y for x,y in PAIRS}, 'paired comparisons')
    for x,y in PAIRS:
        pair_check(reports[x]['panels'],reports[y]['panels'],a['paired'][x+' to '+y])
    return dict(prior_panel_best=best, models=result, charged_positions=work['positions'],
                primary_updates=work['primary'], replay_updates=work['replay'], cpu_seconds=cpu,
                qualification=parent['qualification'], budget_available_positions=0,
                training_admission=0, final_evaluation_admission=0, promotion=False)


def main(audit, parent, audit_sha, parent_sha):
    a,p = (pathlib.Path(x).read_bytes() for x in (audit,parent))
    require(sha(audit_sha) and hashlib.sha256(a).hexdigest() == audit_sha, 'audit SHA256')
    require(sha(parent_sha) and hashlib.sha256(p).hexdigest() == parent_sha, 'parent SHA256')
    return analyze(json.loads(a),json.loads(p))


if __name__ == '__main__':
    print(json.dumps(main(*sys.argv[1:]), indent=2, sort_keys=True, allow_nan=False))
