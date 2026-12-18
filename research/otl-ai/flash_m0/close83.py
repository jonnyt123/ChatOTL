"""Reconcile the remote replay with local recomputation and pinned evidence."""
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter

import action83
from audit81 import require
import challenge83
import guard83
import panel83
import verify83
from panel80 import digest

PINS = {
    'reservation.json':'f582fe0ffeb3d74c6c44330f958dbfc8e866803c3b7ec795b6f3f230d0df046e',
    'action.json':'9a252339d4b23ad8da2e487bb26aab02b875c45c538a65d94009a48f3a32e5ab',
    'initial.json':'f4439711dcfb2924d721abe64292705b812b03f94c53e92c09c6d5b52c4bc034',
    'frozen-output/results.json':'1967bb0659422982112787fa951ed35d9abfcac9eafb485cbe3db95f198596e5'
}


def validate(folder):
    for name,h in PINS.items():
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest()==h,'digest '+name)
    for name,source in [('frozen','ac203fd6984757ce1ea4067dedf96eece837c706'),
                        ('verification','6614dc47ce9ac5d3617f9fc6cc208ec4a0faa0da')]:
        path = folder/(name+'-output')
        require((path/'source.txt').read_text().strip()==source,'CI source')
        expected = {hashlib.sha256((path/key).read_bytes()).hexdigest()+'  '+key
                    for key in ('source.txt','cpu.txt','results.json')}
        require(expected==set((path/'SHA256SUMS').read_text().splitlines()),'CI manifest')


def close(root):
    folder = root/'foundation83'
    validate(folder)
    raw = (folder/'verification-output/results.json').read_bytes()
    replay = json.loads(raw)
    report = verify83.evaluate(root,replay['challenge'])
    require(report==replay['report'],'independent report parity')
    frozen = json.loads((folder/'frozen-output/results.json').read_bytes())['predictions']
    encoder = action83.load_encoder(root/'foundation82/fit-output/encoder.json')
    model = json.loads((folder/'action.json').read_bytes())
    totals = {name:Counter() for name in frozen}
    # Independently enumerate all changes, with no comparison helper.
    for k,rows in dict(panel83.panels(),challenge=challenge83.build()).items():
        mask = []
        for r in rows:
            score = guard83.margin(encoder,model,r['a'],r['b'])
            mask.append(score is not None and score<0)
        for name,values in frozen.items():
            base = replay['challenge'][name] if k=='challenge' else values[k]
            predicted = [1 if veto else y for y,veto in zip(base,mask,strict=True)]
            cells = Counter((r['label'],a,b) for r,a,b in zip(rows,base,predicted,strict=True))
            changes = dict(n=len(rows),before=sum(c for (y,a,b),c in cells.items() if y==a),
                           correct=sum(c for (y,a,b),c in cells.items() if y==b),
                           fixed=sum(c for (y,a,b),c in cells.items() if y==b and y!=a),
                           regressed=sum(c for (y,a,b),c in cells.items() if y==a and y!=b))
            stats = report['panels'][k][name]
            require(all(stats[f]==v for f,v in changes.items()) and stats['sha256']==digest(predicted),'derived counts')
            totals[name].update(changes)
    return dict(totals=totals,report=report,verification_sha256=hashlib.sha256(raw).hexdigest(),
                budget=dict(optimizer_updates=0,closed_form_fits=1,additional_fits=0,
                            additional_training_authorized=False),
                promotion=False,limitations=['Synthetic event inference only.',
                    'The safeguard was designed after inspecting initial errors.',
                    'Only the challenge was created after the safeguard.'])


if __name__=='__main__':
    print(json.dumps(close(Path(sys.argv[1])),indent=2,allow_nan=False))
