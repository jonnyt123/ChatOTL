"""Frozen OTL Nano diagnostic evaluation on existing regression material.
Never counts as final fresh evidence. No optimization or selection on these results.
"""
import hashlib,json,math,pathlib,random,re,resource,statistics,sys,time
import torch
from torch.nn import functional as F
from quality30 import load,Wide,rc,tc,ROOT

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(d):
    names=set()
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        assert pathlib.Path(n).name==n and n not in names and sha(d/n)==h
        names.add(n)
    return names

@torch.inference_mode()
def prediction(m,docs,rows):
    m.eval();nll=[0.]*len(docs);counts=[0]*len(docs)
    windows=[]
    for k,s in enumerate(docs):
        for start in range(0,len(s)-1,96):
            a=list(s[start:start+97]);windows.append((k,a+[tc.PAD]*(97-len(a))))
    for i in range(0,len(windows),16):
        batch=windows[i:i+16];a=torch.tensor([x[1] for x in batch]);y=a[:,1:]
        loss=F.cross_entropy(m(a[:,:-1]).transpose(1,2),y,ignore_index=tc.PAD,reduction='none')
        for (k,_),v,n in zip(batch,loss.sum(1).tolist(),(y!=tc.PAD).sum(1).tolist()):
            nll[k]+=v;counts[k]+=n
    assert all(n>0 for n in counts) and all(math.isfinite(n) for n in nll)
    total=sum(nll);tokens=sum(counts)
    return {'documents':len(docs),'targets':tokens,'token_weighted_ppl':math.exp(total/tokens),
            'document_weighted_ppl':math.exp(statistics.mean(a/b for a,b in zip(nll,counts))),
            'bits_per_utf8_byte':total/(sum(len(r['text'].encode()) for r in rows)*math.log(2)),
            'cases':[{'id':r['id'],'nll':a,'targets':b} for r,a,b in zip(rows,nll,counts)]}

@torch.inference_mode()
def narrative(m,docs,rows):
    m.eval();eligible=[(r['id'],list(d[1:97])) for r,d in zip(rows,docs) if len(d)>=97][:256]
    assert len(eligible)==256
    a=torch.tensor([v for _,v in eligible])
    order=torch.cat((a[:,24:48],a[:,:24],a[:,48:]),1)
    other=torch.cat((a.roll(1,0)[:,:48],a[:,48:]),1)
    def score(x):
        return torch.cat([m(z[:,:-1])[:,71:].log_softmax(-1).gather(2,z[:,72:,None]).squeeze(-1).sum(1) for z in x.split(16)])
    p,q,r=score(a),score(order),score(other)
    assert torch.isfinite(torch.stack((p,q,r))).all()
    cases=[{'id':i,'ordered':x,'shuffled':y,'unrelated':z,'both_correct':x>y and x>z} for (i,_),x,y,z in zip(eligible,p.tolist(),q.tolist(),r.tolist())]
    n=len(cases);k=sum(v['both_correct'] for v in cases);f=k/n;z=1.95996398454
    mid=(f+z*z/(2*n))/(1+z*z/n);rad=z*math.sqrt(f*(1-f)/n+z*z/(4*n*n))/(1+z*z/n)
    return {'total':n,'both_correct':k,'accuracy':f,'wilson95':[mid-rad,mid+rad],'cases':cases}

@torch.inference_mode()
def generate(m,tok,prompt,seed,budget=120,sampling=True):
    m.eval();ids=[tc.BOS]+tok.encode(prompt);new=[];g=torch.Generator().manual_seed(seed)
    first=None;start=time.perf_counter();eos=False
    for _ in range(budget):
        logits=m(torch.tensor([ids[-96:]]))[0,-1].clone();logits[[tc.PAD,tc.BOS,tc.SEP]]=-torch.inf
        if sampling:
            values,indices=logits.topk(40);j=int(indices[torch.multinomial((values/.8).softmax(0),1,generator=g)])
        else:j=int(logits.argmax())
        if first is None:first=time.perf_counter()-start
        if j==tc.EOS:eos=True;break
        new.append(j);ids.append(j)
    elapsed=time.perf_counter()-start;text=tok.decode(new);words=re.findall(r'\w+',text.lower());grams=list(zip(words,words[1:],words[2:]))
    return {'completion':text,'generated_tokens':len(new),'eos':eos,'first_token_seconds':first,'elapsed_seconds':elapsed,
            'trigram_repetition':1-len(set(grams))/len(grams) if grams else None,
            'decode_replacement_character': '\ufffd' in text}

def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(490101)
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    residual=root/'foundation35/quality-output';verify(residual)
    rows=[json.loads(l) for l in (residual/'remaining-official.jsonl').open()]
    assert len(rows)==705 and len({r['id'] for r in rows})==705
    docs=tc.encode(tok,rows)
    frozen=json.loads((ROOT/'NANO_V1_FROZEN.json').read_text())
    spec=frozen['candidate'];d=root/spec['path'];assert frozen['decision']['stop_reason']=='plateau'
    for name,key in [('model-fp32.safetensors','fp32_sha256'),('model-int8.safetensors','int8_sha256'),('model-step492640.pt','checkpoint_sha256')]:assert sha(d/name)==spec[key]
    models={}
    for name,path,step in [('prior',frozen['parent']['path'],468640),('candidate',spec['path'],492640)]:
        m=load(root,path,'model',step,Wide);models[name]=m
        if name=='candidate':
            models['candidate_stored_int8']=rc.verify_quant(m,root/path/'model-int8.safetensors').eval()
    # This panel is reused, including its prompts. It is not eligible as a fresh release test.
    prompts=[];seen=set()
    for r in rows:
        p=re.split(r'(?<=[.!?])\s+',r['text'].strip(),maxsplit=1)[0]
        if 8<=len(tok.encode(p))<=64 and p not in seen:
            prompts.append({'id':str(r['id']),'prompt':p});seen.add(p)
        if len(prompts)==100:break
    assert len(prompts)==100
    # Same seeds and decoding configuration; randomize labels separately for each item.
    blind=[];key=[];rng=random.Random(490103);report={}
    for name,m in models.items():
        p=prediction(m,docs,rows);n=narrative(m,docs,rows)
        report[name]={'prediction':p,'narrative':n,'generation':[]}
        print('NANO50_PREDICTION',name,json.dumps({k:v for k,v in p.items() if k!='cases'}),flush=True)
    for i,row in enumerate(prompts):
        labels=list(models);rng.shuffle(labels);items=[]
        for j,name in enumerate(labels):
            result=generate(models[name],tok,row['prompt'],490200+i)
            report[name]['generation'].append({'id':row['id'],**result})
            label=chr(65+j);items.append({'label':label,'completion':result['completion']})
            key.append({'id':row['id'],'label':label,'variant':name})
        blind.append({'id':row['id'],'prompt':row['prompt'],'requires_ending':True,'outputs':items})
    for name,v in report.items():
        g=v['generation'];elapsed=sum(x['elapsed_seconds'] for x in g)
        v['generation_summary']={'prompts':len(g),'eos':sum(x['eos'] for x in g),'replacement_character':sum(x['decode_replacement_character'] for x in g),
             'median_first_token_seconds':statistics.median(x['first_token_seconds'] for x in g),
             'generated_tokens_per_second':sum(x['generated_tokens'] for x in g)/elapsed,
             'severe_repetition_proxy':sum((x['trigram_repetition'] or 0)>=.25 for x in g),
             'human_review_status':'not_reviewed'}
    # Process peak RSS is for the complete multi-model rehearsal, not isolated per-model memory.
    output={'scope':'frozen step492640 diagnostic on reused regression data; no final gate credited; no human ratings fabricated',
            'decoding':{'mode':'top40_temperature0.8','budget':120,'context':96,'seeds':'490200 + prompt_index'},
            'threads':4,'torch':torch.__version__,'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'source_sha256':sha(residual/'remaining-official.jsonl'),'models':report,'candidate_step':492640,'prior_step':468640,'actual_updates':0,'promotion':'blocked'}
    for name,data in [('benchmark.json',output),('blind-review.json',blind),('review-key.json',key)]:
        (out/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir())))
    print('NANO50_RESULT',json.dumps({'scope':output['scope'],'process_peak_rss_kib':output['process_peak_rss_kib'],
        'models':{k:{'prediction':{a:b for a,b in v['prediction'].items() if a!='cases'},'narrative':{a:b for a,b in v['narrative'].items() if a!='cases'},'generation':v['generation_summary']} for k,v in report.items()}}),flush=True)
if __name__=='__main__':main()
