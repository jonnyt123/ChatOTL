import tempfile, shutil, hashlib
from pathlib import Path
import copy19 as c
with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
 a,b=Path(a),Path(b)
 for p in (a,b):shutil.copy2(c.ROOT/'copy-state.safetensors',p/'copy-state.safetensors')
 c.train(a,320,True);c.train(b,310,True);c.train(b,320,True)
 for name in ('copy-fp32.safetensors','copy-int8.safetensors','copy-state.safetensors'):
  assert (a/name).read_bytes()==(b/name).read_bytes(),name
 print('All three files match byte-for-byte after interruption.')
