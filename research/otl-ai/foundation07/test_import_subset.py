import json
import tempfile
import unittest
from pathlib import Path
from import_subset import import_all, names, normalized, sha


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'provenance').mkdir()
        self.manifest = {'source_readme':'https://example.org/readme', 'license':'CDLA-Sharing-1.0', 'license_url':'https://cdla.dev/sharing-1-0/', 'revision':'fixture', 'splits':[]}
        for split, text, idx in [('train','A little dog sat outside.',1),('dev','She found a blue umbrella.',2),('test','The boy read a book.',3)]:
            self.write(split, text, idx)

    def write(self, split, text, idx, bad_hash=False):
        upstream = 'train' if split == 'train' else 'valid'
        raw = (text + '\n\n').encode()
        data = text.encode()
        prov = (json.dumps({'file':f'tinystories/TinyStoriesV2-GPT4-{upstream}.txt','document_index':idx,'text_bytes':len(data),'text_sha256':'0'*64 if bad_hash else sha(data)})+'\n').encode()
        a,b = names(split)
        (self.root/a).write_bytes(raw)
        (self.root/b).write_bytes(prov)
        self.manifest['splits'] = [r for r in self.manifest['splits'] if r['split'] != split]
        self.manifest['splits'].append({'split':split,'upstream_split':upstream,'bytes':len(raw),'sha256':sha(raw),'provenance_sha256':sha(prov),'documents':1,'normalized_words':len(normalized(text).split())})

    def test_valid_and_no_overwrite(self):
        dest=self.root/'out.jsonl'
        report=import_all(self.root,dest,self.manifest)
        rows=[json.loads(s) for s in dest.read_text().splitlines()]
        self.assertEqual([r['source_split'] for r in rows],['dev','test','train'])
        self.assertTrue(all(r['split']=='quarantine' and r['training_tokens'] is None for r in rows))
        self.assertEqual(report['admitted_training_tokens'],0)
        with self.assertRaises(FileExistsError):import_all(self.root,dest,self.manifest)

    def test_corrupt_raw(self):
        (self.root/'tinystories-train.txt').write_text('bad')
        with self.assertRaisesRegex(ValueError,'integrity'):import_all(self.root,self.root/'out',self.manifest)
        self.assertFalse((self.root/'out').exists())

    def test_document_hash_mismatch(self):
        self.write('train','A little dog sat outside.',1,True)
        with self.assertRaisesRegex(ValueError,'document integrity'):import_all(self.root,self.root/'out',self.manifest)
        self.assertFalse((self.root/'out').exists())

    def test_normalized_cross_split_duplicate(self):
        self.write('train','SHE FOUND A BLUE UMBRELLA!',1)
        with self.assertRaisesRegex(ValueError,'duplicate'):import_all(self.root,self.root/'out',self.manifest)
        self.assertFalse((self.root/'out').exists())

    def test_upstream_id_duplicate(self):
        self.write('test','A different tale entirely.',2)
        with self.assertRaisesRegex(ValueError,'duplicate'):import_all(self.root,self.root/'out',self.manifest)
        self.assertFalse((self.root/'out').exists())

if __name__=='__main__':unittest.main()
