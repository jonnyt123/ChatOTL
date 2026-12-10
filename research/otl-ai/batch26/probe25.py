"""Strict Batch 25 gate checkpoint probe across supported BLAS dispatch choices."""
import json,os,sys,subprocess,tempfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FILES=['gate-fp32.safetensors','gate-int8.safetensors','gate-state.safetensors']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
original={f:sha(ROOT/f) for f in FILES};report={}
flags=Path('/proc/cpuinfo').read_text().split('flags')[1].splitlines()[0].split()
choices=['native','Haswell'] if 'avx2' in flags and 'fma' in flags else ['native']
if all(f in flags for f in ('avx512f','avx512dq','avx512bw','avx512vl')):choices.append('SkylakeX')
with tempfile.TemporaryDirectory() as d:
 for name in choices:
  out=Path(d)/name;out.mkdir();env={k:v for k,v in os.environ.items() if k!='OPENBLAS_CORETYPE'};env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONHASHSEED='0')
  if name!='native':env['OPENBLAS_CORETYPE']=name
  r=subprocess.run([sys.executable,'-c','import gate25 as g,numpy as np,sys; from pathlib import Path; np.show_runtime(); g.train(Path(sys.argv[1]))',str(out)],cwd=ROOT,env=env,capture_output=True,text=True,check=True)
  hashes={f:sha(out/f) for f in FILES};report[name]={'hashes':hashes,'matches':sum(hashes[f]==original[f] for f in FILES),'runtime':r.stdout}
(ROOT/'probe25.json').write_text(json.dumps({'original':original,'configurations':report},indent=2)+'\n');print({k:v['matches'] for k,v in report.items()})
