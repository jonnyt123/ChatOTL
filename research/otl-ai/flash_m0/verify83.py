"""Read-only comparison with the frozen F83 predictions and post-repair holdout."""
import hashlib
import json
from pathlib import Path
import sys
import action83
import audit83
import challenge83
import guard83
import panel83
from audit81 import require
from close82 import compare
from panel80 import digest


def evaluate(root,extra):
    prior = audit83.audit(root)
    folder = root/'foundation83'
    state = audit83.read(folder/'action.json')
    encoder = action83.load_encoder(root/'foundation82/fit-output/encoder.json')
    base = audit83.read(folder/'frozen-output/results.json')
    require(prior['frozen_sha256']==audit83.read(folder/'initial.json')['frozen_sha256'],'frozen fingerprint')
    tests = panel83.panels()
    tests['challenge'] = challenge83.build()
    audit83.validate(tests['challenge'],challenge83.PEOPLE,challenge83.VERBS)
    require(extra.keys()==base['predictions'].keys(),'extra arms')
    result = {}
    for name,rows in tests.items():
        margins = [guard83.margin(encoder,state,r['a'],r['b']) for r in rows]
        result[name] = {}
        for arm,values in base['predictions'].items():
            before = extra[arm] if name=='challenge' else values[name]
            after = [action83.apply(y,m,0.) for y,m in zip(before,margins,strict=True)]
            report = compare(rows,before,after)
            report['sha256'] = digest(after)
            if name in ('holdout','new'):
                report['styles'] = {}
                for group in sorted({r['style'] for r in rows}):
                    parts = [(r,b,a) for r,b,a in zip(rows,before,after,strict=True) if r['style']==group]
                    report['styles'][group]=compare(*zip(*parts))
            result[name][arm] = report
    return dict(panels=result,challenge_sha256=digest(tests['challenge']),
                weights_sha256=hashlib.sha256((folder/'action.json').read_bytes()).hexdigest(),
                optimizer_updates=0,additional_fits=0,promotion=False)


def neural(root,weights,dest):
    import torch
    from frozen83 import setup,features,augment,symmetric,predict,load_file,panel82
    setup('portable')
    with torch.inference_mode():
        folder = root/'foundation82/fit-output'
        encoder = action83.load_encoder(folder/'encoder.json')
        rows,_ = panel82.fit()
        tests = dict(challenge=challenge83.build())
        keys,take,x = features(rows,tests,encoder)
        extra = {}
        for arm in ('role','flash_a','flash_b'):
            z = x if arm=='role' else augment(weights,arm[-1],keys,x,len(rows))
            state = load_file(str(folder/(arm+'.safetensors')))
            require(torch.equal(state['train'],z[:len(rows)]),'feature parity')
            logits = predict(state,symmetric(z[len(rows):]))[take]
            require(torch.isfinite(logits).all(),'finite')
            extra[arm] = (logits-logits[:,:,1:2]).amax(1).argmax(1).tolist()
    report = evaluate(root,extra)
    dest.write_text(json.dumps(dict(challenge=extra,report=report),allow_nan=False)+'\n')
    for name,arms in report['panels'].items():
        print('F83_VERIFIED',name,[(k,v['correct'],v['regressed']) for k,v in arms.items()])


if __name__=='__main__':
    neural(*map(Path,sys.argv[1:]))
