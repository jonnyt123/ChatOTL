"""Independent read-only binary verification of newly retained research outputs."""
import hashlib,json,pathlib,sys
import torch
from audit27_outputs import audit
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    specs=[('f30-scale','foundation30/scale-output','wideff',222640),('f30-grounded','foundation30/grounded-output','response',162640),('f30-human','foundation30/human-output','response',162640),('f31-wide','foundation31/wide-output','model',348640),('f31-context','foundation31/context-output','model',336640),('f31-byte','foundation31/byte-output','byte',162640),('f32-deep','foundation32/deep-output','model',300640),('f32-scale','foundation32/scale-output','wideff',234640),('f32-grounded','foundation32/grounded-output','response',174640)]
    results={name:audit(root/path,stem,step) for name,path,stem,step in specs}
    report={'checkpoints':results,'totals':{k:sum(v[k] for v in results.values()) for k in ('fp32_tensors','int8_tensors','optimizer_states','fp32_bytes','int8_bytes','checkpoint_bytes')},'samplers_restored':sum(v['sampler_restored'] for v in results.values()),'promotion':'blocked'}
    p=out/'audit.json';p.write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  audit.json\n')
    print('F33_AUDIT_RESULT',json.dumps({'totals':report['totals'],'samplers_restored':report['samplers_restored'],'steps':{k:v['step'] for k,v in results.items()}}),flush=True)
if __name__=='__main__':main()
