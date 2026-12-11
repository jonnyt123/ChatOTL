import json
from pathlib import Path
import tempfile
import unittest
from quarantine_gate import filter_quarantine, sha, TRAIN_ID, TEST_ID


def record(uid, split, text):
    file, index = uid.rsplit(':', 1)
    data = text.encode()
    return {'source': 'tinystories-v2-course-subset', 'source_split': split, 'split': 'quarantine',
            'training_tokens': None, 'upstream_id': uid, 'text': text,
            'upstream_provenance': {'file': file, 'document_index': int(index), 'text_sha256': sha(data), 'text_bytes': len(data)}}


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src, self.dst = (Path(self.tmp.name) / n for n in ('in.jsonl', 'out.jsonl'))
        self.train, self.test = 'first one two three last', 'other one two three end'
        self.rows = [record(TRAIN_ID, 'train', self.train), record(TEST_ID, 'test', self.test),
                     record('tinystories/TinyStoriesV2-GPT4-train.txt:5', 'train', 'unique retained narrative')]

    def execute(self):
        self.src.write_text(''.join(json.dumps(r) + '\n' for r in self.rows))
        return filter_quarantine(self.src, self.dst, counts={'train': 2, 'dev': 0, 'test': 1},
                                 train_sha=sha(self.train.encode()), test_sha=sha(self.test.encode()), overlap=3)

    def test_retains_heldout_and_quarantine(self):
        result = self.execute()
        rows = [json.loads(line) for line in self.dst.read_text().splitlines()]
        self.assertEqual([r['upstream_id'] for r in rows], [TEST_ID, self.rows[2]['upstream_id']])
        self.assertEqual(result['admitted_training_tokens'], 0)
        self.assertEqual(result['output_sha256'], sha(self.dst.read_bytes()))
        self.assertEqual(result['input_sha256'], sha(self.src.read_bytes()))
        self.assertEqual(self.src.read_text().count(TRAIN_ID), 1)

    def test_missing_exclusion(self):
        self.rows.pop(0)
        with self.assertRaises(ValueError): self.execute()
        self.assertFalse(self.dst.exists())

    def test_mutated_record(self):
        self.rows[0]['text'] += ' mutation'
        with self.assertRaises(ValueError): self.execute()
        self.assertFalse(self.dst.exists())

    def test_duplicate(self):
        self.rows.append(self.rows[2])
        with self.assertRaises(ValueError): self.execute()
        self.assertFalse(self.dst.exists())

    def test_no_overwrite(self):
        self.dst.write_text('existing')
        with self.assertRaises(FileExistsError): self.execute()
        self.assertEqual(self.dst.read_text(), 'existing')

    def test_reject_admission(self):
        self.rows[2]['training_tokens'] = 4
        with self.assertRaises(ValueError): self.execute()
        self.assertFalse(self.dst.exists())

    def test_reject_wrong_heldout(self):
        self.rows[1] = record(TEST_ID, 'dev', self.test)
        with self.assertRaises(ValueError): self.execute()
        self.assertFalse(self.dst.exists())


if __name__ == '__main__': unittest.main()
