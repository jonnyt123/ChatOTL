"""Compare older matched-pair checkpoint identity under compatible CPU settings."""
import os,subprocess,tempfile,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
files=['paired-fp32.safetensors','paired-int8.safetensors','paired-state.safetensors']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
orig={f:sha(ROOT/f) for f in files};out={}
flags=Path('/proc/cpuinfo').read_text().split('flags')[1].splitlines()[0].split()
configs={'native':{},'default-aten':{'ATEN_CPU_CAPABILITY':'default'}}
if all(f in flags for f in ('avx2','fma','avx512f','avx512dq','avx512bw','avx512vl')):configs['skylakex']={'OPENBLAS_CORETYPE':'SkylakeX'}
if 'avx2' in flags:configs['avx2']={'ATEN_CPU_CAPABILITY':'avx2','MKL_CBWR':'AVX2','OPENBLAS_CORETYPE':'Haswell'}
with tempfile.TemporaryDirectory() as d:
 for name,cfg in configs.items():
  dest=Path(d)/name;dest.mkdir();env={k:v for k,v in os.environ.items() if k not in ('ATEN_CPU_CAPABILITY','MKL_CBWR','OPENBLAS_CORETYPE')};env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONHASHSEED='0',**cfg)
  r=subprocess.run([sys.executable,'-c','import paired25 as p,sys,torch;from pathlib import Path;p.train(Path(sys.argv[1]));print(torch.backends.cpu.get_cpu_capability())',str(dest)],cwd=ROOT,env=env,capture_output=True,text=True,check=True)
  hashes={f:sha(dest/f) for f in files};out[name]={'config':cfg,'cpu':r.stdout,'hashes':hashes,'matches':sum(hashes[f]==orig[f] for f in files)}
(ROOT/'probe-paired27.json').write_text(json.dumps({'original':orig,'configurations':out},indent=2)+'\n');print({k:v['matches'] for k,v in out.items()})
