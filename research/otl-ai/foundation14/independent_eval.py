"""Fixed original-case benchmark, disjoint from training and selection.
Exact full-prompt leakage checks are not semantic deduplication.
"""
import argparse,gzip,hashlib,json,pathlib,re,sys
import torch
from safetensors.torch import load_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation13'))
import resume_control as rc
tc=rc.tc
from prepare import words
from diagnostics import score
def norm(s):return ' '.join(words(s))
def check_leakage(cases,corpus):
    m=json.loads((corpus/'manifest.json').read_text());counts={c['id']:0 for c in cases}
    needles={c['id']:' '+norm(c['prompt'])+' ' for c in cases};docs=0
    for s in m['shards']:
        path=corpus/s['file'];assert rc.digest(path)==s['sha256']
        with gzip.open(path,'rt',encoding='utf-8') as f:
            for l in f:
                r=json.loads(l);text=' '+norm(r['text'])+' ';docs+=1
                for i,p in needles.items():
                    if p in text:counts[i]+=1
    assert docs==m['documents'];return counts,docs
@torch.no_grad()
def free_answer(m,tok,prompt,context):
    seq=[tc.BOS]+tok.encode(prompt);new=[]
    for _ in range(18):
        logits=m(torch.tensor([seq[-context:]]))[0,-1].clone();logits[[tc.PAD,tc.BOS,tc.SEP]]=-float('inf')
        j=int(logits.argmax())
        if j==tc.EOS:break
        new.append(j);seq.append(j)
        if '\n' in tok.decode(new).strip():break
    return tok.decode(new).strip()
def main():
    p=argparse.ArgumentParser();p.add_argument('corpus',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);p.add_argument('--model',action='append',nargs=3,metavar=('NAME','CONTEXT','DIR'),required=True);a=p.parse_args()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    cases=json.loads((pathlib.Path(__file__).parent/'independent-cases.json').read_text())['cases']
    assert len(cases)==24 and len({c['id'] for c in cases})==24
    counts,docs=check_leakage(cases,a.corpus)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA));results={}
    for name,context,d in a.model:
        context=int(context);tc.CONTEXT=context;d=pathlib.Path(d)
        for line in (d/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1);assert pathlib.Path(n).name==n and rc.digest(d/n)==h
        weight=d/('context192-fp32.safetensors' if context==192 else 'control1028-fp32.safetensors')
        m=tc.Model(1028);m.load_state_dict(load_file(str(weight)));m.eval()
        rows=[];metrics={}
        for c in cases:
            pred=free_answer(m,tok,c['prompt'],context)
            aa=score(m,tok,context,c['prompt'],c['answer']);bb=score(m,tok,context,c['prompt'],c['foil'])
            clean=counts[c['id']]==0
            exact=norm(pred)==norm(c['answer'])
            prefix=norm(pred).split()[:len(norm(c['answer']).split())]==norm(c['answer']).split()
            r={**c,'full_prompt_occurrences':counts[c['id']],'generated':pred,'answer_score':aa,'foil_score':bb,'choice_correct':aa>bb,'free_exact':exact,'free_answer_prefix':prefix}
            rows.append(r)
            if clean:
                s=metrics.setdefault(c['kind'],{'n':0,'choice_correct':0,'free_exact':0,'free_answer_prefix':0})
                s['n']+=1;s['choice_correct']+=aa>bb;s['free_exact']+=exact;s['free_answer_prefix']+=prefix
        results[name]={'context':context,'weight_sha256':rc.digest(weight),'metrics':metrics,'cases':rows}
    report={'scope':'original authored diagnostic; full-prompt exact leakage checked; no semantic independence claim','training_documents_scanned':docs,'full_prompt_occurrences':counts,'models':results,'promotion':'blocked'}
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print('AUTHORED_DIAGNOSTICS',json.dumps({'documents':docs,'contaminated_cases':sum(x>0 for x in counts.values()),'models':{k:v['metrics'] for k,v in results.items()}}),flush=True)
if __name__=='__main__':main()
