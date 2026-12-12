"""Foundation16 actual sustained causal pretraining from immutable step 132640.
Never promotes a production model or claims historical Foundation02 lineage.
"""
import argparse,hashlib,json,pathlib,sys,math,time,random
import torch
from safetensors.torch import load_file,save_file
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'foundation13'))
import resume_control as rc
tc=rc.tc
sys.path.insert(0,str(ROOT/'foundation14'))
import diagnostics as diag
sys.path.insert(0,str(ROOT/'foundation15'))
from corpus import load as load_corpus
from fresh_eval import fresh
def digest(p):return rc.digest(p)
def main():
    p=argparse.ArgumentParser();p.add_argument('parent',type=pathlib.Path);p.add_argument('corpus',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);p.add_argument('extension',type=pathlib.Path);p.add_argument('ledger',type=pathlib.Path);p.add_argument('--steps',type=int,default=96000);a=p.parse_args()
    assert a.steps>=12000 and a.steps%12000==0
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(16016);torch.use_deterministic_algorithms(True)
    prior=json.loads((a.parent/'benchmark.json').read_text());assert prior['selected_optimizer_step']==132640
    for line in (a.parent/'SHA256SUMS').read_text().splitlines():
        sha,name=line.split('  ',1);assert pathlib.Path(name).name==name and digest(a.parent/name)==sha
    new=rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA);tok=tc.bpe_class()(new)
    m,o,r,start=tc.load_checkpoint(a.parent/'control1028-step132640.pt');assert start==132640
    assert tc.state_equal(m.state_dict(),load_file(str(a.parent/'control1028-fp32.safetensors')))
    rc.verify_quant(m,a.parent/'control1028-int8.safetensors')
    sets=rc.validation(a.out.parent/'foundation16-valid-source','9690bae966cc751333ae0bc13ead0db1736413cf0d89c313ec3054f80402a413',tok)
    base=rc.evaluate(m,sets);assert abs(base['unseen256']['bits_per_utf8_byte']-prior['final_fp32']['unseen256']['bits_per_utf8_byte'])<.0001
    freshset,freshmeta=fresh(a.out.parent/'foundation16-fresh',tok)
    base_fresh=tc.evaluate(m,*freshset)
    base_diag=diag.evaluate(m,tok,tc.CONTEXT);base_gen=diag.generations(m,tok,tc.CONTEXT)
    docs,manifest=load_corpus(a.corpus,a.extension,a.ledger,tok);tc.batch=rc.packed_batch
    stages=[];best=None;best_score=base['selection256']['bits_per_utf8_byte'];exposures=0
    for i in range(a.steps//12000):
        lr=(.0002,.00018,.00015,.00012,.0001,.00008,.00006,.00004)[min(i,7)]
        for g in o.param_groups:g['lr']=lr
        tr=tc.train(m,o,docs,r,12000,'foundation16-'+str(i+1));exposures+=tr['target_exposures'];step=start+(i+1)*12000
        ev={name:tc.evaluate(m,*sets[j]) for j,name in enumerate(('original128','selection256'))}
        path=a.out/f'control1028-step{step}.pt';tc.save_checkpoint(path,m,o,r,step)
        if ev['selection256']['bits_per_utf8_byte']<best_score and ev['original128']['bits_per_utf8_byte']<=base['original128']['bits_per_utf8_byte']:
            best_score=ev['selection256']['bits_per_utf8_byte'];best=path
        stage={'step':step,'lr':lr,'training':tr,'evaluation':ev,'checkpoint':path.name};stages.append(stage);print('FOUNDATION16_STAGE',json.dumps(stage),flush=True)
    if best is None:best=a.out/stages[-1]['checkpoint'] # retain failed experimental outcome; no promotion
    m,o,r,step=tc.load_checkpoint(best);final=rc.evaluate(m,sets)
    final_fresh=tc.evaluate(m,*freshset)
    x,xo,xr,_=tc.load_checkpoint(best);y,yo,yr,_=tc.load_checkpoint(best)
    tc.train(x,xo,docs,xr,8,'uninterrupted');tc.train(y,yo,docs,yr,4,'interrupted-a')
    recovery=a.out/'recovery.pt';tc.save_checkpoint(recovery,y,yo,yr,step+4)
    y,yo,yr,_=tc.load_checkpoint(recovery);tc.train(y,yo,docs,yr,4,'interrupted-b')
    assert tc.state_equal(x.state_dict(),y.state_dict()) and tc.state_equal(xo.state_dict(),yo.state_dict()) and xr.getstate()==yr.getstate();recovery.unlink()
    save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(a.out/'control1028-fp32.safetensors'))
    qm=tc.quantize(m,a.out/'control1028-int8.safetensors');rc.verify_quant(m,a.out/'control1028-int8.safetensors')
    quant=rc.evaluate(qm,sets);quant_fresh=tc.evaluate(qm,*freshset);assert all(quant[k]['bits_per_utf8_byte']-final[k]['bits_per_utf8_byte']<.02 for k in final)
    final_diag=diag.evaluate(m,tok,tc.CONTEXT);final_gen=diag.generations(m,tok,tc.CONTEXT)
    quant_diag=diag.evaluate(qm,tok,tc.CONTEXT);quant_gen=diag.generations(qm,tok,tc.CONTEXT)
    report={'scope':'independent control only; no production promotion','parent_commit':'87cba10888517f4a2b3f97b7d3609ced08b05dac','corpus_commit':'ce1036993b9128aad66eb24d8e10fd6f5580fd66','extension_commit':'5f0f285cf49b3d83d9786ada063cefb5740e625a','ledger_commit':'53454f2f3b8ba207d53edac72719cc6ffc1ffdc4','prior_optimizer_updates':start,'actual_additional_updates':a.steps,'additional_target_exposures':exposures,'selected_optimizer_step':step,'selected_checkpoint':best.name,'corpus_documents':len(docs),'corpus_tokens':manifest['tokens_1028'],'stages':stages,'baseline':base,'final_fp32':final,'final_int8_storage_dequantized':quant,'baseline_diagnostics':base_diag,'final_diagnostics':final_diag,'int8_diagnostics':quant_diag,'baseline_generation':base_gen,'final_generation':final_gen,'int8_generation':quant_gen,'recovery_bit_exact':True,'recovery_test_updates':16,'historical_continuation_admitted_tokens':0,'fresh_holdout':freshmeta,'baseline_fresh':base_fresh,'final_fresh':final_fresh,'int8_fresh':quant_fresh,'promotion':'blocked','selection_policy':'heldout loss only; narrative/instruction diagnostics reported independently; retain parent for tradeoffs'}
    (a.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in sorted(a.out.iterdir())))
    print('FOUNDATION16_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('stages','baseline_diagnostics','final_diagnostics','int8_diagnostics','baseline_generation','final_generation','int8_generation')}),flush=True)
    print('FOUNDATION16_DIAGNOSTICS',json.dumps({k:report[k]['metrics'] for k in ('baseline_diagnostics','final_diagnostics','int8_diagnostics','baseline_generation','final_generation','int8_generation')}),flush=True)
if __name__=='__main__':main()
