import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch
from safetensors.torch import save
from checkpoint_audit import audit_archive, tensor_inventory, validate_adamw


def fixture():
    tensors = {'p': torch.ones(3, 2), 'm': torch.zeros(3, 2), 'v': torch.ones(3, 2), 's': torch.tensor(12.), 'rng': torch.tensor([1, 2], dtype=torch.uint8)}
    spec = {'parameters': [{'parameter': 'p', 'exp_avg': 'm', 'exp_avg_sq': 'v', 'step': 's'}], 'other_tensors': ['rng']}
    return tensors, spec


class CheckpointAuditTests(unittest.TestCase):
    def test_archive_inventory(self):
        tensors, spec = fixture()
        raw = save(tensors)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'fixture.zip'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('parent/state.safetensors', raw)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            report = audit_archive(path, {'parent/state.safetensors': spec}, sha,
                                   {'parent/state.safetensors': hashlib.sha256(raw).hexdigest()})
            self.assertEqual(report['optimizer_layouts_checked'], 1)
            self.assertEqual(report['tensor_files']['parent/state.safetensors']['tensors']['p']['shape'], [3, 2])
            self.assertFalse(report['training_qualification'])
            with self.assertRaises(ValueError):
                audit_archive(path, {}, '0' * 64, {})

    def test_optimizer_fail_closed(self):
        for name, bad in [('v', -torch.ones(3, 2)), ('m', torch.zeros(2, 2)), ('s', torch.tensor(1.5)), ('p', torch.full((3, 2), float('nan')))]:
            tensors, spec = fixture()
            tensors[name] = bad
            with self.assertRaises(ValueError):
                validate_adamw(tensors, spec)
        tensors, spec = fixture()
        spec['other_tensors'] = []
        with self.assertRaises(ValueError):
            validate_adamw(tensors, spec)

    def test_nonfinite_inventory_and_scalars(self):
        with self.assertRaises(ValueError):
            tensor_inventory({'bad': torch.tensor(float('inf'))})
        self.assertEqual(tensor_inventory({'scalar': torch.tensor(1.)})['scalar']['elements'], 1)
        self.assertEqual(tensor_inventory({'empty': torch.empty(0)})['empty']['elements'], 0)


if __name__ == '__main__':
    unittest.main()
