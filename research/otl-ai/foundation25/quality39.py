"""Evaluate causal models on remaining official validation rows and quarantined editions.
New official IDs are explicitly disjoint from every pool reconstructed by fresh34.
External editions are out-of-domain diagnostics, not historically cleared test data.
"""
import json,pathlib,sys,hashlib
import torch
from quality30 import load,Wide,Deep12,Expanded,rc,tc,ROOT
from fresh34 import fresh
from narrative35 import narrative
def verify(d):
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(d/n)==h
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(350099)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA));fset,meta=fresh(out.parent/'fresh',tok)
    residual=root/'foundation35/quality-output';verify(residual)
    remaining=[json.loads(l) for l in (residual/'remaining-official.jsonl').open()];assert len(remaining)==705
    assert not {r['id'] for r in remaining}&set(meta['selected_ids'])
    source=root/'foundation35/diverse-output';verify(source);manifest=json.loads((source/'manifest.json').read_text());assert manifest['training_admission']==0
    rows=[json.loads(l) for l in (source/'candidate.jsonl').open()];assert len(rows)==1827
    candidates={}
    for book in manifest['sources']:
        rr=[{'text':r['text'],'id':r['id']} for r in rows if r['source_book']==book['id']]
        assert rr;candidates[str(book['id'])]=(tc.encode(tok,rr),rr)
    holdout=(tc.encode(tok,remaining),remaining) if remaining else None
    def evaluate(m):
        report={'f33_regression':{'perplexity':tc.evaluate(m,*fset),'narrative':narrative(m,fset[0])},'external_editions':{}}
        if holdout:
            report['remaining_official']={'perplexity':tc.evaluate(m,*holdout)}
            if sum(len(d)>=97 for d in holdout[0])>=128:report['remaining_official']['narrative']=narrative(m,holdout[0])
        for k,(docs,rr) in candidates.items():
            v={'perplexity':tc.evaluate(m,docs,rr)}
            if sum(len(d)>=97 for d in docs)>=128:v['narrative']=narrative(m,docs)
            report['external_editions'][k]=v
        return report
    specs=[('wide-earlier','foundation30/wide-output','model',324640,Wide),('wide-f34','foundation34/wide-output','model',396640,Wide),('wide-f33','foundation33/wide-output','model',372640,Wide),('deep-f34','foundation34/deep-output','model',324640,Deep12),('scale-f34','foundation34/scale-output','wideff',258640,Expanded)]
    results={name:evaluate(load(root,path,stem,step,cls)) for name,path,stem,step,cls in specs}
    raw=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in remaining).encode()
    (out/'remaining-official.jsonl').write_bytes(raw)
    report={'results':results,'remaining_official_documents':len(remaining),'remaining_official_sha256':hashlib.sha256(raw).hexdigest(),'remaining_official_ids':[r['id'] for r in remaining],'f33_regression_documents':len(fset[0]),'external_candidate_manifest_sha256':rc.digest(source/'manifest.json'),'external_scope':'nine previously quarantined editions; no admission; full historical overlap unknown; not an independent historical clearance','promotion':'blocked'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(''.join(f'{rc.digest(p)}  {p.name}\n' for p in sorted(out.iterdir())))
    print('F39_QUALITY_RESULT',json.dumps({k:v for k,v in report.items() if k!='remaining_official_ids'}),flush=True)
if __name__=='__main__':main()
