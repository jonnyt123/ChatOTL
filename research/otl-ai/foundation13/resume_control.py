"""Resume the verified independent 1028-token control on persisted audited shards.
No Foundation02 lineage, production promotion, or historical corpus admission.
"""
import argparse,array,functools,gzip,hashlib,json,math,pathlib,random,sys,time
import torch
from safetensors.torch import load_file,save_file
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/'foundation12'))
import train_control as tc
from prepare import acquire,segments
from tokenizer_mapping import read,build,OLD_SHA,NEW_SHA
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check_manifest(root):
    expected={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        assert pathlib.Path(name).name==name and len(h)==64 and name not in expected
        assert digest(root/name)==h,name;expected[name]=h
    assert {'control772-state.pt','migration-state.pt','control1028-state.pt','control1028-fp32.safetensors','control1028-int8.safetensors','benchmark.json','qualification.json'}<=expected.keys()
    return expected
def check_migration(root,mapping):
    old,oo,_,os=tc.load_checkpoint(root/'control772-state.pt')
    new,no,_,ns=tc.load_checkpoint(root/'migration-state.pt')
    assert os==ns==320 and old.vocab==772 and new.vocab==1028
    op=dict(old.named_parameters());np=dict(new.named_parameters())
    for name,p in op.items():
        q=np[name]
        if name=='embed.weight':
            assert torch.equal(q[:772],p)
            assert torch.equal(q[772:],torch.stack([p[x].mean(0) for x in mapping['decompositions']]))
        else:assert torch.equal(p,q)
        for key,val in oo.state[p].items():
            x=no.state[q][key]
            if name=='embed.weight' and torch.is_tensor(val) and val.shape==p.shape:
                assert torch.equal(val,x[:772]) and not x[772:].count_nonzero()
            else:assert tc.state_equal(val,x)
    return {'old_embedding_rows_exact':772,'new_embedding_rows_exact':256,'optimizer_states':len(no.state),'new_moments_zero':True}
def verify_quant(model,path):
    saved=load_file(str(path))
    reconstructed={}
    for name,p in model.state_dict().items():
        p=p.detach().cpu()
        if p.ndim==2:
            scale=p.abs().amax(1,keepdim=True).clamp_min(1e-8)/127
            q=(p/scale).round().clamp(-127,127).to(torch.int8)
            assert saved[name+'.q'].dtype==torch.int8 and torch.equal(saved[name+'.q'],q)
            assert torch.equal(saved[name+'.scale'],scale)
            reconstructed[name]=q.float()*scale
        else:
            assert torch.equal(saved[name],p);reconstructed[name]=saved[name]
    m=tc.Model(model.vocab);m.load_state_dict(reconstructed);return m
def load_docs(root,tok):
    m=json.loads((root/'manifest.json').read_text())
    assert m['historical_continuation_admitted_tokens']==0 and m['documents']==199859
    assert m['tokens_1028']==102777676 and m['tokens_772']==108732630
    @functools.lru_cache(maxsize=262144)
    def piece(s):return tuple(tok.encode(s))
    docs=[];last=-1;total=0;total_old=0
    for shard in m['shards']:
        path=root/shard['file'];assert digest(path)==shard['sha256'];n=0;t=0;o=0
        with gzip.open(path,'rt',encoding='utf-8') as f:
            for line in f:
                r=json.loads(line);i=r['upstream_id'];s=r['text']
                assert i>last and i!=569570;last=i
                assert hashlib.sha256(s.encode()).hexdigest()==r['text_sha256']
                ids=array.array('H',[tc.BOS]);ids.extend(j for p in tok.pieces(s) for j in piece(p));ids.append(tc.EOS)
                assert len(ids)==r['tokens_1028']
                if n<8:assert list(ids)==[tc.BOS]+tok.encode(s)+[tc.EOS]
                docs.append(ids);n+=1;t+=len(ids);o+=r['tokens_772']
        assert (n,t,o)==(shard['documents'],shard['tokens_1028'],shard['tokens_772'])
        total+=t;total_old+=o;print('SHARD_VERIFIED',shard['file'],n,t,flush=True)
    assert (len(docs),total,total_old)==(m['documents'],m['tokens_1028'],m['tokens_772'])
    return docs,m
def packed_batch(docs,rng):
    data=[]
    for _ in range(8):
        s=rng.choice(docs);start=rng.randrange(max(1,len(s)-tc.CONTEXT))
        a=list(s[start:start+tc.CONTEXT+1]);data.append(a+[tc.PAD]*(tc.CONTEXT+1-len(a)))
    a=torch.tensor(data,dtype=torch.long);return a[:,:-1],a[:,1:]
def validation(root,expected,tok):
    root.mkdir(parents=True,exist_ok=False);src=acquire('valid',root);rows=[]
    for i,part in segments(src):
        if i>=1024:break
        if not part.strip():continue
        s='\n'.join(l.strip() for l in part.decode('utf-8').splitlines() if l.strip())
        rows.append({'id':i,'text':s})
    raw=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
    assert len(rows)==1024 and hashlib.sha256(raw).hexdigest()==expected
    splits=[rows[:128],rows[128:384],rows[384:640]]
    return [(tc.encode(tok,x),x) for x in splits]
def evaluate(model,sets):return {name:tc.evaluate(model,docs,rows) for name,(docs,rows) in zip(('original128','selection256','unseen256'),sets)}
PROMPTS=['The little rabbit found a red key.','Maya wanted to help her brother.','A small boat drifted toward an island.','The teacher opened a box of old maps.','A fox heard a strange sound in the woods.','One evening a baker forgot to close the door.','A young girl noticed a bird with a hurt wing.','Leo put his new shoes beside the door.']
def samples(model,tok):
    rows=[tc.generate(model,tok,p,mode,12012+i) for i,p in enumerate(PROMPTS) for mode in (False,True)]
    greedy=[r['word_trigram_repetition'] for r in rows if r['mode']=='greedy' and r['word_trigram_repetition'] is not None]
    return {'samples':rows,'mean_greedy_trigram_repetition':sum(greedy)/max(1,len(greedy))}
def main():
    p=argparse.ArgumentParser();p.add_argument('parent',type=pathlib.Path);p.add_argument('corpus',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);p.add_argument('--steps',type=int,default=12000);a=p.parse_args()
    assert a.steps>=4000 and a.steps%4000==0
    a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(13013);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    sums=check_manifest(a.parent);prior=json.loads((a.parent/'benchmark.json').read_text());assert prior['actual_training_steps']==640 and prior['promotion']=='blocked'
    old=read(tc.ROOT/'foundation11/tokenizer.json',OLD_SHA);new=read(tc.ROOT/'foundation12/tokenizer-extension.json',NEW_SHA)
    mapping=build(old,new);tok=tc.bpe_class()(new);assert tok.size==1028
    migration=check_migration(a.parent,mapping)
    m,o,r,start=tc.load_checkpoint(a.parent/'control1028-state.pt')
    assert start==640 and tc.state_equal(m.state_dict(),load_file(str(a.parent/'control1028-fp32.safetensors')))
    parent_quant=verify_quant(m,a.parent/'control1028-int8.safetensors')
    sets=validation(a.out.parent/'foundation13-valid-source',prior['corpus']['corpus']['valid']['sha256'],tok)
    baseline=evaluate(m,sets);base_q=tc.evaluate(parent_quant,*sets[0])
    assert abs(baseline['original128']['bits_per_utf8_byte']-prior['final_fp32']['bits_per_utf8_byte'])<0.0001
    assert abs(base_q['bits_per_utf8_byte']-prior['int8_storage_dequantized_eval']['bits_per_utf8_byte'])<0.0001
    base_samples=samples(m,tok)
    docs,manifest=load_docs(a.corpus,tok);tc.batch=packed_batch
    stages=[];best_path=None;best_score=baseline['selection256']['bits_per_utf8_byte'];updates=0;total_exposures=0
    for i in range(a.steps//4000):
        lr=(0.001,0.0005,0.00025)[min(i,2)]
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,docs,r,4000,'sustained-'+str(i+1));updates+=4000;total_exposures+=tr['target_exposures']
        # Use selection set for model selection; final unseen split is reported once.
        ev={name:tc.evaluate(m,*sets[j]) for j,name in enumerate(('original128','selection256'))}
        path=a.out/f'control1028-step{start+updates}.pt';tc.save_checkpoint(path,m,o,r,start+updates)
        if ev['selection256']['bits_per_utf8_byte']<best_score and ev['original128']['bits_per_utf8_byte']<=baseline['original128']['bits_per_utf8_byte']:
            best_score=ev['selection256']['bits_per_utf8_byte'];best_path=path
        stage={'step':start+updates,'lr':lr,'training':tr,'evaluation':ev,'checkpoint':path.name}
        stages.append(stage);print('SUSTAINED_STAGE',json.dumps(stage),flush=True)
    if best_path is None:raise RuntimeError('no candidate improves both selection and baseline original validation')
    m,o,r,step=tc.load_checkpoint(best_path)
    final=evaluate(m,sets);assert final['unseen256']['bits_per_utf8_byte']<=baseline['unseen256']['bits_per_utf8_byte'],'unseen regression; parent preserved'
    # Checkpoint interruption proof with the same dataset, optimizer, RNG and schedule.
    x,xo,xr,_=tc.load_checkpoint(best_path);y,yo,yr,_=tc.load_checkpoint(best_path)
    tc.train(x,xo,docs,xr,8,'uninterrupted');tc.train(y,yo,docs,yr,4,'interrupted-a')
    recovery=a.out/'recovery-test.pt';tc.save_checkpoint(recovery,y,yo,yr,step+4)
    y,yo,yr,_=tc.load_checkpoint(recovery);tc.train(y,yo,docs,yr,4,'interrupted-b')
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate()
    recovery.unlink()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'control1028-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'control1028-int8.safetensors');verify_quant(m,a.out/'control1028-int8.safetensors')
    quant=evaluate(qm,sets);assert all(quant[k]['bits_per_utf8_byte']-final[k]['bits_per_utf8_byte']<.02 for k in final)
    final_samples=samples(m,tok);quant_samples=samples(qm,tok)
    report={'scope':'independent fresh-control lineage only; no production promotion','parent_commit':'0ffef933e5a915d4a44096fc50af046e2bd0d5d1','corpus_commit':'ce1036993b9128aad66eb24d8e10fd6f5580fd66','parent_file_sha256':sums,'parent_migration_verified':migration,'parent_fp32_and_int8_verified':True,'corpus_documents':len(docs),'corpus_tokens_1028':manifest['tokens_1028'],'prior_optimizer_updates':start,'actual_additional_updates':updates,'additional_target_exposures':total_exposures,'selected_optimizer_step':step,'selected_checkpoint':best_path.name,'stages':stages,'baseline':baseline,'final_fp32':final,'final_int8_storage_dequantized':quant,'baseline_generation':base_samples,'final_generation':final_samples,'int8_generation':quant_samples,'recovery_bit_exact':True,'recovery_test_updates':16,'promotion':'blocked','historical_checkpoint_recovered':False,'historical_continuation_admitted_tokens':0}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    files=sorted(a.out.iterdir());(a.out/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in files))
    print('SUSTAINED_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('baseline_generation','final_generation','int8_generation','parent_file_sha256','stages')}),flush=True)
    print('GENERATION_METRICS',json.dumps({k:v['mean_greedy_trigram_repetition'] for k,v in [('baseline',base_samples),('fp32',final_samples),('int8',quant_samples)]}),flush=True)
if __name__=='__main__':main()
