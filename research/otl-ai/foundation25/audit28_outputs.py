"""Independent retained output verification. No checkpoint training in this process."""
import hashlib,json,pathlib,sys
import torch
from audit27_outputs import audit
def main():
    root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);results={}
    specs=[('wide','foundation28/wide-output','model',276640),('scale','foundation28/scale-output','wideff',198640),('depth','foundation28/migrate-output','model',264640),('byte-control','foundation24/byte-output','byte',156640)]
    for name,path,stem,step in specs:
        results[name]=audit(root/path,stem,step)
    p=out/'audit.json';p.write_text(json.dumps(results,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  audit.json\n')
    print('F29_INDEPENDENT_AUDIT',json.dumps(results),flush=True)
if __name__=='__main__':main()
