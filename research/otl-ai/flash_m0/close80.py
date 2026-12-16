"""Audit frozen selective results against independently decoded labels."""
from pathlib import Path
import hashlib
import json
import sys
from audit80 import build, check, truth, run


def compare(rows,selected,base):
    check(len(selected)==len(rows) and all(y is None or (type(y) is int and y in range(3))
          for y in selected),'selective predictions')
    labels = [truth(r) for r in rows]
    check(all((x is None)==(y==1) for x,y in zip(selected,labels,strict=True)),
          'unexpected routing coverage for controlled grammar')
    def counts(mask):
        indices = [i for i,r in enumerate(rows) if mask(r) and selected[i] is not None]
        return dict(answered=len(indices),correct=sum(selected[i]==labels[i] for i in indices),
                    whole_correct=sum(base['whole'][i]==labels[i] for i in indices),
                    strongest_correct=sum(base['strongest_clause'][i]==labels[i] for i in indices))
    return dict(total=len(rows),abstained=selected.count(None),all_answered=counts(lambda r:True),
                active=counts(lambda r:r['voice']=='active'),passive=counts(lambda r:r['voice']=='passive'),
                entailment=counts(lambda r:r['label']==0),contradiction=counts(lambda r:r['label']==2))


def close(original,selective):
    summary = run(original)
    data = json.loads(original.read_bytes())
    other = json.loads(selective.read_bytes())
    check(other['panel']==summary['panel'] and other['promotion'] is False and
          other['optimizer_updates']==0 and set(other['predictions'])=={'a','b'},'selective scope')
    rows = build()
    summary['selective'] = {k:compare(rows,values,data['models'][k]['predictions'])
                             for k,values in other['predictions'].items()}
    summary['selective_sha256'] = hashlib.sha256(selective.read_bytes()).hexdigest()
    summary['limitations'] = ['Synthetic directed predicates with distinct actors.',
        'Selective grammar abstentions are not neutral predictions.',
        'No natural-corpus, production, or general language qualification.']
    return summary


if __name__=='__main__':
    print(json.dumps(close(*map(Path,sys.argv[1:])),indent=2))
