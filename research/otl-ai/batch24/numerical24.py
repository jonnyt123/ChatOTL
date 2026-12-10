"""Compare CPU dispatch/reduction configurations with exact input checkpoint."""
import json,os,subprocess,sys,tempfile,hashlib
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
ROOT=Path(__file__).resolve().parent
CONFIGS={'reference':{},'pinned-avx2-a':{'ATEN_CPU_CAPABILITY':'avx2','MKL_CBWR':'AVX2','OPENBLAS_CORETYPE':'Haswell'},'pinned-avx2-b':{'ATEN_CPU_CAPABILITY':'avx2','MKL_CBWR':'AVX2','OPENBLAS_CORETYPE':'Haswell'},'aten-default':{'ATEN_CPU_CAPABILITY':'default'}}
with tempfile.TemporaryDirectory() as directory:
 base=Path(directory);out={}
 for name,config in CONFIGS.items():
  dest=base/name;dest.mkdir();env={k:v for k,v in os.environ.items() if k not in ('ATEN_CPU_CAPABILITY','MKL_CBWR','OPENBLAS_CORETYPE')};env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',**config)
  code='import factcopy24 as f,torch,sys,shutil; from pathlib import Path; d=Path(sys.argv[1]); shutil.copy2(f.ROOT/f.FILES[2],d/f.FILES[2]); f.train(d,2110,True); print(torch.backends.cpu.get_cpu_capability()); print(torch.__config__.show())'
  run=subprocess.run([sys.executable,'-c',code,str(dest)],cwd=ROOT,env=env,capture_output=True,text=True,check=True)
  out[name]={'environment':config,'torch_config':run.stdout,'stderr':run.stderr,'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.safetensors')}}
  ref=load_file(str(base/'reference'/'fact24-fp32.safetensors'));alt=load_file(str(dest/'fact24-fp32.safetensors'));d=np.concatenate([(alt[k]-ref[k]).ravel().astype(np.float64) for k in sorted(ref)]);orig=np.concatenate([ref[k].ravel().astype(np.float64) for k in sorted(ref)])
  out[name]['max_abs']=float(np.abs(d).max());out[name]['relative_l2']=float(np.linalg.norm(d)/max(np.linalg.norm(orig),1e-12));out[name]['identical_files']=sum(v==out['reference']['sha256'][k] for k,v in out[name]['sha256'].items())
 (ROOT/'numerical24.json').write_text(json.dumps(out,indent=2)+'\n');print({k:{a:b for a,b in v.items() if a not in ('torch_config','stderr','sha256')} for k,v in out.items()})
