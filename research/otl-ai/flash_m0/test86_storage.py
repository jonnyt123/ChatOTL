import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile
from close86 import check_states


class Storage(TestCase):
    def sample(self,changes):
        with TemporaryDirectory() as tmp:
            for name,step in [('resume',1192),('final',1200)]:
                with ZipFile(Path(tmp)/(name+'.pt'),'w') as z:
                    z.writestr(name+'/byteorder','little')
                    values = [1.]*13+[step,-.25,.1]*13+[0.]
                    for i,x in enumerate(values):
                        data = struct.pack('<f',x)
                        if name=='resume':
                            data = changes.get(i,data)
                        z.writestr(name+'/data/'+str(i),data)
            check_states(Path(tmp))

    def test_valid(self):
        self.sample({})

    def test_corruption(self):
        for index,data,reason in [(13,struct.pack('<f',1200),'step'),
                                  (14,b'','size'),
                                  (15,struct.pack('<f',-1),'value'),
                                  (14,struct.pack('<f',float('nan')),'value'),
                                  (52,b'','rng')]:
            with self.subTest(index=index),self.assertRaisesRegex(ValueError,reason):
                self.sample({index:data})
