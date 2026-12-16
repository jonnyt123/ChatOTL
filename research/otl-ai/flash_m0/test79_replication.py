import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from audit79_replication import losses, manifest, sha, snapshot


class ReplicationEvidence(unittest.TestCase):
    def test_loss_count(self):
        with self.assertRaisesRegex(ValueError, 'coverage'):
            losses([1.] * 5980)

    def test_replay(self):
        x = [1.] * 6000
        losses(x)
        x[-1] = 2.
        with self.assertRaisesRegex(ValueError, 'replay'):
            losses(x)

    def test_nonfinite(self):
        with self.assertRaisesRegex(ValueError, 'coverage'):
            losses([float('nan')] + [1.] * 5999)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'data').write_bytes(b'abc')
            (root/'SHA256SUMS').write_text(sha(b'abc')+'  ./data\n')
            manifest(root)
            (root/'data').write_bytes(b'abd')
            with self.assertRaisesRegex(ValueError, 'hashes'):
                manifest(root)

    def test_storage(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'checkpoint.pt'
            with ZipFile(p, 'w') as z:
                z.writestr('checkpoint/data.pkl', b'partial')
            with self.assertRaisesRegex(ValueError, 'coverage'):
                snapshot(p)
