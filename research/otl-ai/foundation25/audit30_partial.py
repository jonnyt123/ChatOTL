"""Independent audit and regression smoke tests for recovered Foundation30 candidates."""
import hashlib,json,pathlib,sys
import torch
from audit27_outputs import audit
from context31 import migrate,prefix_probe,Wide,tc,rc,ROOT
sys.path.insert(0,str(ROOT/'foundation24'))
from byte31 import ShiftByte,ByteResponse
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(310031)
    specs=[('wide','foundation30/wide-output','model',324640),('ending','foundation30/ending-output','model',276640),('context','foundation30/context-output','model',312640),('deep','foundation30/deep-output','model',288640)]
    result={name:audit(root/path,stem,step) for name,path,stem,step in specs}
    tc.CONTEXT=96;tc.Model=Wide
    m,o,r,step=tc.load_checkpoint(root/'foundation30/wide-output/model-step324640.pt');assert step==324640
    tok=tc.bpe_class()(rc.read(ROOT/'foundation12/tokenizer-extension.json',rc.NEW_SHA))
    baseline=prefix_probe(m,tok,96);assert baseline['pairs']==96 and baseline['both_correct']==0
    new,no,report=migrate(m,o);expanded=prefix_probe(new,tok,256);assert expanded['pairs']==96
    tc.CONTEXT=96
    old=ByteResponse(1028).eval();shift=ShiftByte(1028).eval();missing,unexpected=shift.load_state_dict(old.state_dict(),strict=False)
    assert missing==['byte_shift'] and not unexpected
    x=torch.tensor([[257,65,66,67,258]]);y=torch.tensor([[257,65,66]])
    def logits(q,y):
        a,b,c=q.byte_encode(x);return q.byte_decode(x,a,b,c,y)[0]
    with torch.no_grad():
        byte_delta=max(float((logits(old,y[:,:n])-logits(shift,y[:,:n])).abs().max()) for n in (1,2,3))
        assert byte_delta<1e-6,byte_delta
    report={'audits':result,'context_migration_smoke':report,'short_probe':{k:v for k,v in baseline.items() if k!='cases'},'expanded_probe':{k:v for k,v in expanded.items() if k!='cases'},'byte_zero_shift_logit_delta':byte_delta,'promotion':'blocked'}
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n');(out/'SHA256SUMS').write_text(hashlib.sha256((out/'audit.json').read_bytes()).hexdigest()+'  audit.json\n')
    print('F32_AUDIT_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
