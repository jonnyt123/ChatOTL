"""Four-arm factorial engineering smoke. Real data is never imported.
All arms receive identical fixture draws, 8 updates, 4 examples/update.
Separate evaluation processes isolate FP32 vs dequantized INT8 RSS.
"""
import argparse,json,pathlib,random,resource,statistics,subprocess,sys,tempfile,time,platform
from model import *
from smoke import quant_roundtrip,sha
from safetensors.torch import load_file

def config(arch,tok):
    return Config(tok.vocab,128,4,4,384) if arch=='small' else Config(tok.vocab,192,6,6,576)

@torch.inference_mode()
def metrics(m,tok,rows):
    m.eval();nll=0.;eos_nll=0.;bytes_=0;tf=0;records=[]
    for row in rows:
        x,y=collate([row],tok,m.config.context);z=m(x)
        per=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='none')
        mask=(y!=-100)&(y!=EOS);nll+=float(per[mask].sum());eos_nll+=float(per[y==EOS].sum());bytes_+=len(row['answer'].encode());tf+=int(((z.argmax(-1)==EOS)&(y==EOS)).sum())
        ids=[BOS,USER]+tok.encode(row['prompt'])+[ASSISTANT];out=[];reason='budget'
        start=time.perf_counter();first=None
        for _ in range(48):
            if len(ids)>m.config.context:reason='context';break
            logits=m(torch.tensor([ids]))[0,-1].clone();logits[[PAD,BOS,USER,ASSISTANT]]=-torch.inf
            assert torch.isfinite(logits[EOS:]).all()
            j=int(logits.argmax())
            if first is None:first=time.perf_counter()-start
            if j==EOS:reason='eos';break
            ids.append(j);out.append(j)
        elapsed=time.perf_counter()-start
        try:text=tok.decode(out);malformed=False
        except UnicodeDecodeError:text=tok.decode(out,errors='replace');malformed=True
        records.append({'id':row['id'],'expected':row['answer'],'text':text,'exact':text==row['answer'],'stop_reason':reason,'eos':reason=='eos','malformed':malformed,'empty':not text,'generated_tokens':len(out),'generated_utf8_bytes':len(text.encode()),'first_decision_seconds':first,'elapsed_seconds':elapsed})
    n=len(rows);total=sum(r['elapsed_seconds'] for r in records)
    return {'examples':n,'answer_bytes':bytes_,'answer_bits_per_utf8_byte_excluding_eos':nll/(bytes_*math.log(2)),
        'mean_eos_nll':eos_nll/n,'teacher_forced_eos':tf,'free_eos':sum(r['eos'] for r in records),'exact':sum(r['exact'] for r in records),
        'empty':sum(r['empty'] for r in records),'malformed':sum(r['malformed'] for r in records),
        'median_first_decision_ms':1000*statistics.median(r['first_decision_seconds'] for r in records),
        'tokens_per_second':sum(r['generated_tokens'] for r in records)/total,
        'utf8_bytes_per_second':sum(r['generated_utf8_bytes'] for r in records)/total,'records':records}

def evaluate(checkpoint,quant,output):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    rows=fixtures();fh=digest(canonical(rows));d=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert d['fixtures_sha256']==fh and d['step']==8
    tok=Tokenizer.restore(d['tokenizer']);m=Flash(Config(**d['config']))
    if quant:
        q=load_file(str(quant));state={}
        for k,p in m.state_dict().items():state[k]=q[k+'.q'].float()*q[k+'.scale'] if p.ndim==2 else q[k]
        m.load_state_dict(state)
        del q,state
    else:m.load_state_dict(d['model'])
    del d
    val=[r for r in rows if r['split']=='smoke_validation']
    # Warmup before timings, fixed 16 cases for all arms and precision variants.
    m.eval()
    with torch.inference_mode():m(torch.tensor([[BOS,USER,ASSISTANT]]))
    result=metrics(m,tok,val);result['process_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result['rss_scope']='isolated evaluation process including torch runtime and checkpoint loading, not model-only memory'
    output.write_text(json.dumps(result,indent=2)+'\n')

def main(out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    rows=fixtures();train=[r for r in rows if r['split']=='train'];fh=digest(canonical(rows))
    tokens={'bytes':Tokenizer(),'pairs':Tokenizer.fit(train)}
    arms={};cpu_start=time.process_time()
    for arch in ('small','medium'):
        for kind,tok in tokens.items():
            key=arch+'-'+kind;c=config(arch,tok)
            torch.manual_seed(52001);m=Flash(c);o=optimizer(m);rng=random.Random(52002)
            draws=random.Random(52002);draw_ids=[[draws.choice(train)['id'] for _ in range(4)] for _ in range(8)]
            with tempfile.TemporaryDirectory() as temp:
                p=pathlib.Path(temp);save(p/'initial.pt',m,o,rng,0,tok,fh)
                tr=train_steps(m,o,rng,train,tok,8);save(p/'final.pt',m,o,rng,8,tok,fh)
                a,ao,ar,start,at=restore(p/'initial.pt',fh)
                one=train_steps(a,ao,ar,train,at,4,start);save(p/'half.pt',a,ao,ar,4,at,fh)
                a,ao,ar,start,at=restore(p/'half.pt',fh);two=train_steps(a,ao,ar,train,at,4,start)
                assert equal(m.state_dict(),a.state_dict()) and equal(o.state_dict(),ao.state_dict()) and rng.getstate()==ar.getstate()
                assert tr['losses']==one['losses']+two['losses']
                q=quant_roundtrip(m,p/'q.safetensors')
                for mode in ('fp32','stored_int8'):
                    subprocess.run([sys.executable,__file__,'--evaluate',str(p/'final.pt'),'--quant',str(p/'q.safetensors') if mode=='stored_int8' else 'none','--output',str(p/(mode+'.json'))],check=True,timeout=180)
                arms[key]={'config':asdict(c),'parameters':sum(x.numel() for x in m.parameters()),'training':tr,'replay_updates':8,'recovery_bit_exact':True,'draws_sha256':digest(canonical(draw_ids)),
                    'fp32':json.loads((p/'fp32.json').read_text()),'stored_int8':json.loads((p/'stored_int8.json').read_text()),'checkpoint_sha256':sha(p/'final.pt'),'stored_int8_sha256':sha(p/'q.safetensors')}
            print('FLASH52_ARM',key,json.dumps({k:v if k not in ('fp32','stored_int8') else {a:b for a,b in v.items() if a!='records'} for k,v in arms[key].items()}),flush=True)
    assert len({v['draws_sha256'] for v in arms.values()})==1
    cpu_model=next((l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown')
    report={'scope':'factorial synthetic integration only; no real training or final evaluation','actual_primary_updates':32,'actual_replay_updates':32,'training_examples_per_arm':32,'validation_examples_per_arm':16,'seed':52001,'torch':torch.__version__,'cpu':cpu_model,'platform':platform.platform(),'training_threads':2,'evaluation_threads':4,'parent_process_cpu_seconds':time.process_time()-cpu_start,'architecture_selected':False,'tokenizer_selected':False,'arms':arms}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(f"{sha(out/'benchmark.json')}  benchmark.json\n")
    print('FLASH52_FACTORIAL',json.dumps({k:v for k,v in report.items() if k!='arms'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',nargs='?',type=pathlib.Path);p.add_argument('--evaluate',type=pathlib.Path);p.add_argument('--quant');p.add_argument('--output',type=pathlib.Path);a=p.parse_args()
    if a.evaluate:evaluate(a.evaluate,None if a.quant=='none' else pathlib.Path(a.quant),a.output)
    else:main(a.out)
