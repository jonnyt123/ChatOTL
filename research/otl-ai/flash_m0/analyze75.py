"""Read-only F75 contextual alignment closure; all historical panels preserved."""
import hashlib
import json
import math
import pathlib
import sys
from analyze72 import require,sha,matrix,binary_check,pair_check

ARMS=('context_control_a','context_align_a','context_control_b','context_align_b')
OLD=('context_control_a','context_wide_a','context_control_b','context_wide_b')
PAIRS=(('context_control_a','context_align_a'),('context_control_b','context_align_b'),
       ('f74_context_control_a','context_align_a'),('f74_context_control_b','context_align_b'))
PARENT='38a181d755d66262ae9f73c4346543527f146835'
PARENT_AUDIT='a925d191bdda4b233a9aa5bb05d63b56d910fd6fab90d0a1a6cfd86ddd7a704e'
PARENT_CLOSURE='b2bea8544aa0dff753af369b10cde3c5841696b81997bd6d18f02dd4bbeb446e'
CORPUS='530e618006e7a8acafcda8115013eed695d1f2d47d2b8ee41345a2dd1429ecfa'
FRESH='snli/fresh73_dev'
SEEDS={a:73031 if a.endswith('_a') else 73067 for a in ARMS}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def fresh_check(fresh):
    rows=fresh['identities']
    require(fresh['source']=='snli/validation' and len(rows)==fresh['count'] and
            len(rows)%3==0 and 32<=len(rows)//3<=120 and fresh['digest']==digest(rows),'fresh scope')
    groups=set()
    indices=set()
    sentences=set()
    for off in range(0,len(rows),3):
        g=rows[off:off+3]
        require([z['label'] for z in g]==[0,1,2] and
                all(z['source']=='snli' and z['split']=='validation' for z in g),'fresh source labels')
        require(len({z['group'] for z in g})==1 and bool(g[0]['group']) and g[0]['group'] not in groups,'fresh group')
        groups.add(g[0]['group'])
        require(all(len(z['sentence_sha256'])==2 and all(sha(h) for h in z['sentence_sha256']) for z in g),'sentence hashes')
        require(len({z['sentence_sha256'][0] for z in g})==1 and len({z['sentence_sha256'][1] for z in g})==3,'matched premise')
        ids={z['index'] for z in g}
        hs={h for z in g for h in z['sentence_sha256']}
        require(len(ids)==3 and not ids&indices and not hs&sentences,'fresh duplicate')
        indices.update(ids)
        sentences.update(hs)
    return len(rows)


def triplet_check(t,count,correct):
    require(t['count']==count and all(type(t[k]) is int and 0<=t[k]<=count for k in ('complete','three_distinct_predictions','both_neutral_and_contradiction')),'triplet counts')
    require(t['complete']<=min(t['three_distinct_predictions'],t['both_neutral_and_contradiction']) and
            3*t['complete']<=correct and 2*t['both_neutral_and_contradiction']<=correct,'triplet accounting')


def replicated(models):
    out={}
    keys=tuple(models['context_control_a']['scores'])
    metrics={k:lambda z,k=k:z['scores'][k] for k in keys}
    metrics.update(pooled_nli=lambda z:z['nli_correct'],
                   fresh_complete=lambda z:z['fresh_triplets']['complete'],
                   old_complete=lambda z:z['triplets']['complete'],
                   hans_nonentailment=lambda z:z['hans_nonentailment'],
                   role_binary=lambda z:z['role']['both_binary_correct'])
    for key,fn in metrics.items():
        differences=[fn(models['context_align_'+s])-fn(models['context_control_'+s]) for s in ('a','b')]
        out[key]=dict(seed_a=differences[0],seed_b=differences[1],mean=sum(differences)/2,
                      improves_both=all(x>0 for x in differences),nonregresses_both=all(x>=0 for x in differences))
    return out

def check_control(current,frozen):
    require(set(current['panels'])==set(frozen['panels']),'control panel coverage')
    for k,p in current['panels'].items():
        require(p['prediction_sha256']==frozen['panels'][k]['prediction_sha256'] and
                p['confusion']==frozen['panels'][k]['confusion'],'control reproduction')
    require(current['triplets']==frozen['triplets'] and current['fresh_triplets']==frozen['fresh_triplets'] and
            current['structural']['groups']==frozen['structural']['groups'],'control structural reproduction')


def analyze(a, parent):
    require(a['optimizer_updates'] == a['training_admission'] == 0 and a['promotion'] is False, 'audit disposition')
    require(sha(a['retained_commit'], 40) and len(a['hashes']) == 25 and all(sha(h) for h in a['hashes'].values()), 'immutable output')
    scope = a['scope']
    require(scope['schema'] == 'F75-contextual-alignment-v1' and scope['parent'] == PARENT and scope['parent_audit'] == PARENT_AUDIT and scope['parent_closure']==PARENT_CLOSURE and scope['seeds']==SEEDS, 'parent binding')
    require(scope['manifest'] == CORPUS == a['hashes']['manifest.json'], 'corpus binding')
    require(scope['route_updates'] == scope['training_admission'] == scope['final_evaluation_admission'] == 0 and scope['promotion'] is False, 'scope disposition')
    work = scope['work']
    require(work == dict(arms=list(ARMS), primary=23920, replay=80, positions=49152000, positions_per_update=2048, cpu_cap_seconds=43200), 'scope budget')
    require(sorted(r['arm'] for r in a['ledger']) == sorted(ARMS), 'ledger arms')
    for r in a['ledger']:
        require((r['primary_updates'],r['replay_updates'],r['positions'],r['status']) == (5980,20,12288000,'complete') and 0 < r['cpu'] <= 1800, 'ledger limits')
    cpu = sum(r['cpu'] for r in a['ledger'])
    require(cpu <= work['cpu_cap_seconds'], 'CPU budget')
    require(a['exposure'] == parent['audit']['exposure'], 'matched historical exposure')
    current, frozen = a['reports'], a['frozen74']
    require(set(current) == set(ARMS) and set(frozen) == set(OLD), 'report arms')
    prior = parent['reports']
    historical=set(prior['context_control_a']['panels'])
    fresh_count=fresh_check(scope['fresh'])
    require(set(scope['matched_training_triplets'])=={'snli','mnli'} and all(500<=n<=5980 for n in scope['matched_training_triplets'].values()),'matched coverage')
    require(FRESH in historical and scope['fresh']==parent['scope']['fresh'] and fresh_count==360,'historical panel identity')
    require(scope['architecture']=={'control':'exact unique anchors only','align':'exact unique anchors + masked cosine soft alignment with null fallback for unmatched tokens'} and scope['parameters']==329977,'architecture binding')
    require(scope['objectives']=={'control':'F71 binding','align':'F71 binding'} and scope['traces']==parent['scope']['traces'] and scope['matched_training_triplets']==parent['scope']['matched_training_triplets'],'matched supervision')
    keys=historical
    best={k:max(parent['comparison']['prior_panel_best'][k],*(r['panels'][k]['exact'] for r in prior.values())) for k in historical}
    result = {}
    for name,r in {**current, **{'f74_'+k:v for k,v in frozen.items()}}.items():
        panels = r['panels']
        require(set(panels) == keys and set(r['binary_diagnostics']) == {k for k in keys if not k.startswith('paws')}, 'panel coverage')
        for k,p in panels.items():
            n = 2 if k.startswith(('paws','hans')) else 3
            require(matrix(p['confusion'],n) == (p['count'],p['exact']) and p['count'] == (fresh_count if k==FRESH else prior['context_control_a']['panels'][k]['count']), 'panel totals')
            require(sha(p['prediction_sha256']) and math.isfinite(p['nll']) and p['nll'] >= 0 and 0 <= p['max_delta'] <= 2e-5, 'panel precision')
            if name.startswith('f74_') and k in historical:
                old = prior[name[4:]]['panels'][k]
                require(p['prediction_sha256'] == old['prediction_sha256'] and p['confusion'] == old['confusion'], 'frozen prediction drift')
        binary = {k:binary_check(d,panels[k]) for k,d in r['binary_diagnostics'].items()}
        role = r['structural']['groups']['all']
        require(role['count'] == 160 and role['preferred']+role['tied']+role['inverted'] == 160 and 0 <= role['both_binary_correct'] <= 160, 'role totals')
        if name in current:
            require(r['parameters'] == 329977 and r['tensors'] == r['optimizer_states'] == 13 and 0 <= r['structural']['max_delta'] <= 2e-5, 'checkpoint coverage')
        triplet_check(r['triplets'],180,panels['snli/contrast_dev']['exact'])
        triplet_check(r['fresh_triplets'],fresh_count//3,panels[FRESH]['exact'])
        scores = {k:p['exact'] for k,p in panels.items()}
        delta = {k:scores[k]-best[k] for k in keys}
        h = panels['hans/test']
        result[name] = dict(scores=scores, delta_vs_prior_panel_best=delta,
                            all_panels_nonregressing=all(x>=0 for x in delta.values()),
                            nli_correct=sum(scores[k] for k in ('snli/test','mnli/validation_matched','mnli/validation_mismatched')),
                            hans_entailment=h['confusion'][0][0], hans_nonentailment=h['confusion'][1][1],
                            argument_swaps=h['diagnostics'].get('swapped_definite_arguments/1',[0,0]),
                            role=role, triplets=r['triplets'], fresh_triplets=r['fresh_triplets'], binary_diagnostics=binary)
    for suffix in ('a','b'):
        arm='context_control_'+suffix
        check_control(current[arm],frozen[arm])
    reports = {**current, **{'f74_'+k:v for k,v in frozen.items()}}
    require(set(a['paired']) == {x+' to '+y for x,y in PAIRS}, 'paired comparisons')
    for x,y in PAIRS:
        pair_check(reports[x]['panels'],reports[y]['panels'],a['paired'][x+' to '+y])
    return dict(prior_panel_best=best, models=result, replicated_effects=replicated(result), fresh_count=fresh_count, matched_training_triplets=scope['matched_training_triplets'], charged_positions=work['positions'],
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
