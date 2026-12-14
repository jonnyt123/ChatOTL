"""Read-only audit of the frozen OTL Nano candidate, with actual full reports.
No training, no weight redistribution, no release qualification claim.
"""
import hashlib,json,pathlib,sys
import torch
from safetensors.torch import load_file
from audit27_outputs import audit
from nano_decision import assess
from nano48 import prediction,narrative,generate,verify,sha,Wide,rc,tc,ROOT
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(490101)
    frozen=json.loads((ROOT/'NANO_V1_FROZEN.json').read_text())
    parent=root/frozen['parent']['path'];candidate=root/frozen['candidate']['path']
    pa=json.loads((parent/'benchmark.json').read_text());ca=json.loads((candidate/'benchmark.json').read_text())
    for d,spec in ((parent,frozen['parent']),(candidate,frozen['candidate'])):
        verify(d);b=(d/'benchmark.json').read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==spec['benchmark_blob']
    decision=assess(pa,[ca]);assert decision['stop_reason']=='plateau' and decision['selected_step']==492640
    assert decision['post47_updates_spent']==0 and not decision['release_qualified']
    for file,key in [('model-fp32.safetensors','fp32_sha256'),('model-int8.safetensors','int8_sha256'),('model-step492640.pt','checkpoint_sha256')]:
        assert sha(candidate/file)==frozen['candidate'][key]
    tokenizer=ROOT/'foundation12/tokenizer-extension.json';b=tokenizer.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==frozen['tokenizer_blob']
    binary=audit(candidate,'model',492640)
    scale=audit(root/'foundation47/scale-output','wideff',306640)
    tc.Model=Wide;tc.CONTEXT=96
    tok=tc.bpe_class()(rc.read(tokenizer,rc.NEW_SHA))
    m,o,r,step=tc.load_checkpoint(candidate/'model-step492640.pt');assert step==492640
    assert tc.state_equal(m.state_dict(),load_file(str(candidate/'model-fp32.safetensors')))
    for p in m.parameters():
        s=o.state[p]
        assert s['exp_avg'].shape==p.shape==s['exp_avg_sq'].shape
    qm=rc.verify_quant(m,candidate/'model-int8.safetensors').eval()
    m.eval()
    # Offline inference check on fixed input; no internet or new parameters.
    prompt='A small bird rested on a branch.'
    first=generate(m,tok,prompt,490001);second=generate(m,tok,prompt,490001)
    assert first['completion']==second['completion'] and first['eos']==second['eos']
    report={'frozen':frozen,'decision':decision,'candidate_audit':binary,'scale_audit':scale,
            'offline_reload_deterministic_generation':True,'actual_updates':0,
            'qualification':'blocked; final independent dataset and human review not complete'}
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(f"{sha(out/'audit.json')}  audit.json\n")
    print('NANO49_AUDIT',json.dumps({'decision':decision,'candidate':{k:v for k,v in binary.items() if k!='sha256'},'scale':{k:v for k,v in scale.items() if k!='sha256'},'offline_reload_deterministic_generation':True}),flush=True)
if __name__=='__main__':main()
