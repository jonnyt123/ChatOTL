"""Independent read-only audit of retained Foundation27 checkpoint bytes."""
import hashlib,json,pathlib,sys
import torch
from safetensors.torch import load_file
SPECS=(('paired','response',156640),('scale','wideff',186640),('ending','model',264640),('byte','byte',162640))
def require(v,msg):
    if not v:raise ValueError(msg)
def audit(root,stem,step):
    hashes={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        require(pathlib.Path(n).name==n and n not in hashes,'unsafe or duplicate checksum entry')
        p=root/n
        with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        require(actual==h,n+' checksum mismatch');hashes[n]=h
    fp=root/(stem+'-fp32.safetensors');qf=root/(stem+'-int8.safetensors');cp=root/f'{stem}-step{step}.pt'
    require({fp.name,qf.name,cp.name}<=hashes.keys(),'uncovered checkpoint files')
    full=load_file(str(fp));quant=load_file(str(qf));d=torch.load(cp,map_location='cpu',weights_only=True)
    require(d['steps']==step and d['vocab']==1028,'step or vocab mismatch')
    require(full.keys()==d['model'].keys(),'model keys mismatch')
    expected=set()
    for name,p in full.items():
        require(torch.isfinite(p).all() and torch.equal(p,d['model'][name]),name+' FP32 mismatch')
        if p.ndim==2:
            scale=p.abs().amax(1,keepdim=True).clamp_min(1e-8)/127
            q=(p/scale).round().clamp(-127,127).to(torch.int8)
            require(quant[name+'.q'].dtype==torch.int8 and torch.equal(quant[name+'.q'],q),name+' INT8 mismatch')
            require(torch.equal(quant[name+'.scale'],scale),name+' scale mismatch')
            expected.update((name+'.q',name+'.scale'))
        else:
            require(torch.equal(quant[name],p),name+' unquantized mismatch');expected.add(name)
    require(expected==quant.keys(),'unexpected quantized tensor keys')
    opt=d['optimizer'];states=opt['state'];ids=[i for g in opt['param_groups'] for i in g['params']]
    require(len(ids)==len(set(ids)) and set(states)<=set(ids) and len(states)>0,'optimizer parameter IDs')
    for i,s in states.items():
        require({'step','exp_avg','exp_avg_sq'}<=s.keys(),'missing optimizer moments')
        require(s['exp_avg'].shape==s['exp_avg_sq'].shape,'moment shape mismatch')
        require(torch.isfinite(s['exp_avg']).all() and torch.isfinite(s['exp_avg_sq']).all() and (s['exp_avg_sq']>=0).all(),'nonfinite optimizer state')
        require(torch.isfinite(torch.as_tensor(s['step'])).all() and float(s['step'])>0,'invalid optimizer step')
    import random
    r=random.Random();r.setstate(d['sampler'])
    return {'step':step,'fp32_tensors':len(full),'int8_tensors':len(quant),'optimizer_states':len(states),'optimizer_parameter_ids':len(ids),'fp32_bytes':fp.stat().st_size,'int8_bytes':qf.stat().st_size,'checkpoint_bytes':cp.stat().st_size,'sha256':hashes,'weights_only_deserialized':True,'fp32_exact':True,'int8_exact':True,'sampler_restored':True,'promotion':'blocked'}
if __name__=='__main__':
    torch.set_num_threads(2)
    base=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
    result={name:audit(base/(name+'-output'),stem,step) for name,stem,step in SPECS}
    p=out/'audit.json';p.write_text(json.dumps(result,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  audit.json\n')
    print('F28_INDEPENDENT_AUDIT',json.dumps(result),flush=True)
