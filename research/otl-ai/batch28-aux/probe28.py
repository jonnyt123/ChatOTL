"""Reproduce Batch27 exact original router bytes on compatible local backends."""
import os,subprocess,tempfile,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
flags=Path('/proc/cpuinfo').read_text().split('flags')[1].splitlines()[0].split();configs=['native'];
if 'avx2' in flags and 'fma' in flags:configs.append('Haswell')
if all(f in flags for f in ('avx512f','avx512dq','avx512bw','avx512vl')):configs.append('SkylakeX')
names=['fp32','int8','state'];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();original={n:sha(ROOT/f'batch27-{n}.safetensors') for n in names};out={}
with tempfile.TemporaryDirectory() as d:
 for name in configs:
  dest=Path(d)/name;dest.mkdir();env={k:v for k,v in os.environ.items() if k!='OPENBLAS_CORETYPE'};env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0');
  if name!='native':env['OPENBLAS_CORETYPE']=name
  r=subprocess.run([sys.executable,'-c','import router27 as r,sys,numpy as np;from pathlib import Path;np.show_runtime();r.fit(Path(sys.argv[1]))',str(dest)],cwd=ROOT,env=env,capture_output=True,text=True,check=True)
  hashes={n:sha(dest/f'router-{n}.safetensors') for n in names};out[name]={'hashes':hashes,'matches':sum(hashes[n]==original[n] for n in names),'runtime':r.stdout}
(ROOT/'probe28.json').write_text(json.dumps({'original':original,'configs':out},indent=2)+'\n');print({k:v['matches'] for k,v in out.items()})
