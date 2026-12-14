"""Run both independently initialized Flash engineering candidates.
Eight synthetic updates per candidate + eight replay updates for exact recovery.
No held-out qualification, no external dataset, no public weight distribution.
"""
import argparse, json, pathlib, random, statistics, tempfile, time
import torch
from safetensors.torch import save_file,load_file
from model import *

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def quant_roundtrip(m,path):
    state=m.state_dict();q={}
    for k,p in state.items():
        p=p.detach().cpu().contiguous()
        if p.ndim==2:
            scale=p.abs().amax(1,keepdim=True).clamp_min(1e-8)/127
            q[k+'.q']=(p/scale).round().clamp(-127,127).to(torch.int8)
            q[k+'.scale']=scale
        else:q[k]=p
    save_file(q,str(path));loaded=load_file(str(path));assert equal(q,loaded)
    restored={}
    for k,p in state.items():
        restored[k]=loaded[k+'.q'].float()*loaded[k+'.scale'] if p.ndim==2 else loaded[k]
    n=Flash(m.config);n.load_state_dict(restored);n.eval()
    assert all(torch.isfinite(p).all() for p in n.parameters())
    return n

@torch.inference_mode()
def score(m,rows,tok):
    m.eval();nll=count=ends=hits=0
    for row in rows:
        x,y=collate([row],tok,m.config.context);z=m(x)
        nll+=float(F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='sum'))
        count+=int(y.ne(-100).sum());ends+=int(y.eq(EOS).sum())
        hits+=int(((z.argmax(-1)==EOS)&y.eq(EOS)).sum())
    return {'response_target_nll':nll/count,'response_targets':count,'teacher_forced_eos_exact':hits,'eos_targets':ends}

def main(out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    rows=fixtures();train=[r for r in rows if r['split']=='train'];validation=[r for r in rows if r['split']=='smoke_validation']
    fh=digest(canonical(rows));tokens={'bytes':Tokenizer(),'pairs':Tokenizer.fit(train)}
    configs={'small':Config(tokens['bytes'].vocab,128,4,4,384),'medium':Config(tokens['pairs'].vocab,192,6,6,576)}
    results={}
    for name,c in configs.items():
        tok=tokens['bytes' if name=='small' else 'pairs']
        torch.manual_seed(51001);m=Flash(c);o=optimizer(m);rng=random.Random(51002)
        initial=score(m,validation,tok)
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d);save(p/'initial.pt',m,o,rng,0,tok,fh)
            tr=train_steps(m,o,rng,train,tok,8);save(p/'final.pt',m,o,rng,8,tok,fh)
            a,ao,ar,start,at=restore(p/'initial.pt',fh)
            first=train_steps(a,ao,ar,train,at,4,start);save(p/'half.pt',a,ao,ar,4,at,fh)
            a,ao,ar,start,at=restore(p/'half.pt',fh);second=train_steps(a,ao,ar,train,at,4,start)
            assert equal(m.state_dict(),a.state_dict()) and equal(o.state_dict(),ao.state_dict())
            assert rng.getstate()==ar.getstate() and tr['losses']==first['losses']+second['losses']
            b,bo,br,step,bt=restore(p/'final.pt',fh);assert step==8 and equal(m.state_dict(),b.state_dict())
            prompt=validation[0]['prompt'];g=generate(m,tok,prompt,16)
            assert g==generate(b,bt,prompt,16)
            q=quant_roundtrip(m,p/'stored-int8.safetensors')
            # Synthetic validation is an engineering sanity check, never a model selection gate.
            final=score(m,validation,tok);quant=score(q,validation,tok)
            x,y=collate(validation[:4],tok,c.context);m.eval();q.eval()
            def bench(model):
                times=[]
                with torch.inference_mode():
                    for _ in range(3):model(x)
                    for _ in range(20):
                        t=time.perf_counter();model(x);times.append(time.perf_counter()-t)
                return {'batch':len(x),'positions':x.numel(),'median_forward_ms':statistics.median(times)*1000}
            with torch.inference_mode():delta=float((m(x)-q(x)).abs().max())
            results[name]={'config':asdict(c),'parameters':sum(p.numel() for p in m.parameters()),'tokenizer':tok.manifest(),
                'train_tokens':sum(len(tok.encode(r['prompt']))+len(tok.encode(r['answer'])) for r in train),
                'validation_tokens':sum(len(tok.encode(r['prompt']))+len(tok.encode(r['answer'])) for r in validation),
                'initial':initial,'final':final,'stored_int8_dequantized':quant,'maximum_quantized_logit_delta':delta,
                'training':tr,'replay_updates':8,'recovery_bit_exact':True,'reload_generation_exact':True,
                'optimizer_states':len(o.state),'checkpoint_sha256':sha(p/'final.pt'),'checkpoint_bytes':(p/'final.pt').stat().st_size,
                'stored_int8_bytes':(p/'stored-int8.safetensors').stat().st_size,'stored_int8_sha256':sha(p/'stored-int8.safetensors'),
                'fp32_forward':bench(m),'stored_int8_forward':bench(q),'generation_smoke':g,
                'binary_retention':'temporary smoke binaries checked and discarded; hashes are evidence only'}
        print('FLASH51_ARM',name,json.dumps({k:v for k,v in results[name].items() if k not in ('tokenizer','generation_smoke')}),flush=True)
    report={'scope':'synthetic engineering smoke only, no external base weights or Nano data, no everyday-chat qualification',
        'torch':torch.__version__,'threads':2,'fixtures_sha256':fh,'training_fixtures':len(train),'validation_fixtures':len(validation),
        'actual_primary_updates':16,'actual_replay_updates':16,'real_training_authorized':False,'release_qualified':False,
        'architecture_selected':False,'tokenizer_selected':False,'arms':results}
    for n,v in [('benchmark.json',report),('fixtures.json',rows),('tokenizers.json',{k:t.manifest() for k,t in tokens.items()})]:
        (out/n).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir())))
    print('FLASH51_RESULT',json.dumps({k:v for k,v in report.items() if k!='arms'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=pathlib.Path);main(p.parse_args().out)
