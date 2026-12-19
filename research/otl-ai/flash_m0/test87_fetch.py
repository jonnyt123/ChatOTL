import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import fetch87 as f


class Fetch(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root/'snli.zip'
        self.tmp = self.root/'snli.partial'

    def run_fetch(self,download):
        with patch.object(f.subprocess,'run',side_effect=download) as run, \
             patch.object(f,'SNLI_SIZE',4),patch.object(f,'SNLI_SHA',hashlib.sha256(b'pass').hexdigest()), \
             patch('builtins.print'):
            f.fetch(self.root)
        return run.call_count

    def test_timeout_then_success(self):
        def get(cmd,check):
            if cmd[-1]==f.SNLI_URL:
                self.tmp.write_bytes(b'x')
                raise f.subprocess.CalledProcessError(28,cmd)
            self.assertFalse(self.tmp.exists())
            self.tmp.write_bytes(b'pass')
        self.assertEqual(self.run_fetch(get),2)
        self.assertEqual(self.dest.read_bytes(),b'pass')
        self.assertFalse(self.tmp.exists())

    def test_reject_wrong_hash_or_size(self):
        for payload in (b'fail',b'pas'):
            with self.assertRaisesRegex(ValueError,'archive integrity'):
                self.run_fetch(lambda cmd,check:self.tmp.write_bytes(payload))
            self.assertFalse(self.dest.exists() or self.tmp.exists())

    def test_bounded(self):
        calls = []
        def fail(cmd,check):
            calls.append(cmd[-1])
            raise f.subprocess.CalledProcessError(28,cmd)
        with self.assertRaises(OSError):
            self.run_fetch(fail)
        self.assertEqual(calls,list(f.URLS)*2)
