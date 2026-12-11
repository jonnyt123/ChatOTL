import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from reassemble import restore, git_blob_sha


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'src'
        self.root.mkdir()
        self.dest = self.root.parent / 'out'
        self.files = []
        for split in ('train','dev','test'):
            for prefix, ext in (('', 'txt'), ('provenance/', 'jsonl')):
                name = f'{prefix}tinystories-{split}.{ext}'
                chunks = [b'hello\r\n', 'caf\u00e9\n'.encode()]
                parts = []
                for i, data in enumerate(chunks):
                    p = f'data/{name}.part{i:03d}'
                    path = self.root / p
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    parts.append({'path': p, 'sha': git_blob_sha(data)})
                whole = b''.join(chunks)
                self.files.append({'name':name,'parts':parts,'sha256':hashlib.sha256(whole).hexdigest(),'source_blob':git_blob_sha(whole)})
        self.save()

    def save(self):
        (self.root/'chunk-manifest.json').write_text(json.dumps({'files':self.files}))

    def test_roundtrip(self):
        r = restore(self.root,self.dest)
        self.assertEqual(len(r['files']),6)
        self.assertEqual(r['admitted_training_tokens'],0)
        self.assertEqual((self.dest/'tinystories-train.txt').read_bytes(),b'hello\r\ncaf\xc3\xa9\n')
        with self.assertRaises(FileExistsError): restore(self.root,self.dest)

    def test_corruption(self):
        (self.root/self.files[-1]['parts'][0]['path']).write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError,'chunk hash'): restore(self.root,self.dest)
        self.assertFalse(self.dest.exists())

    def test_wrong_source_hash(self):
        self.files[-1]['sha256'] = '0'*64
        self.save()
        with self.assertRaisesRegex(ValueError,'source hash'): restore(self.root,self.dest)
        self.assertFalse(self.dest.exists())

    def test_reordered_chunks(self):
        self.files[0]['parts'].reverse()
        self.save()
        with self.assertRaisesRegex(ValueError,'order'): restore(self.root,self.dest)
        self.assertFalse(self.dest.exists())

    def test_missing_file(self):
        self.files.pop()
        self.save()
        with self.assertRaisesRegex(ValueError,'inventory'): restore(self.root,self.dest)
        self.assertFalse(self.dest.exists())

    def test_known_git_hash(self):
        self.assertEqual(git_blob_sha(b'hello\n'),'ce013625030ba8dba906f756967f9e9ca394464a')


if __name__ == '__main__': unittest.main()
