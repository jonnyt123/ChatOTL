"""Independent read-only binary verification of newly retained research outputs."""
import hashlib,json,pathlib,sys
import torch
from audit27_outputs import audit
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    specs=[('wide','foundation34/wide-output','model',396640),('deep','foundation34/deep-output','model',324640),('scale','foundation34/scale-output','wideff',258640),('context','foundation34/context-output','model',372640),('grounded','foundation34/grounded-output','response',198640),('human','foundation34/human-output','response',174640),('byte','foundation34/byte-output','byte',162640),('narrative','foundation35/narrative-output','model',378640)]
    results={name:audit(root/path,stem,step) for name,path,stem,step in specs}
    report={'checkpoints':results,'totals':{k:sum(v[k] for v in results.values()) for k in ('fp32_tensors','int8_tensors','optimizer_states','fp32_bytes','int8_bytes','checkpoint_bytes')},'samplers_restored':sum(v['sampler_restored'] for v in results.values()),'promotion':'blocked'}
    p=out/'audit.json';p.write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  audit.json\n')
    print('F38_AUDIT_RESULT',json.dumps({'totals':report['totals'],'samplers_restored':report['samplers_restored'],'steps':{k:v['step'] for k,v in results.items()}}),flush=True)
if __name__=='__main__':main()
