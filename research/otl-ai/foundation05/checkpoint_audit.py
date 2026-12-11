"""Read-only tensor inventory of a verified ZIP; explicit AdamW layout checks."""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import torch
from safetensors.torch import load

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'foundation03'))
from verify_archive import ARCHIVE_SHA, EXPECTED, verify


def tensor_inventory(tensors):
    if not tensors:
        raise ValueError('empty tensor file')
    result = {}
    for name, tensor in sorted(tensors.items()):
        if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
            raise ValueError('nonfinite tensor: ' + name)
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        result[name] = {'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
                        'elements': tensor.numel(), 'sha256': hashlib.sha256(raw).hexdigest()}
    return result


def validate_adamw(tensors, spec):
    """Require explicit mapping and account for every tensor, without guessing names."""
    used = set()
    groups = spec['parameters']
    if not groups:
        raise ValueError('empty optimizer parameter mapping')
    for group in groups:
        keys = [group[k] for k in ('parameter', 'exp_avg', 'exp_avg_sq', 'step')]
        if len(set(keys)) != 4 or used.intersection(keys):
            raise ValueError('optimizer mapping contains reused keys')
        used.update(keys)
        p, m, v, s = (tensors[k] for k in keys)
        if not all(t.is_floating_point() for t in (p, m, v)) or m.shape != p.shape or v.shape != p.shape:
            raise ValueError('optimizer parameter/moment shape or type mismatch: ' + keys[0])
        if not all(torch.isfinite(t).all().item() for t in (p, m, v, s)) or (v < 0).any().item():
            raise ValueError('invalid optimizer tensor: ' + keys[0])
        if s.numel() != 1 or s.is_complex() or s.dtype == torch.bool:
            raise ValueError('invalid optimizer step: ' + keys[0])
        step = s.item()
        if step < 0 or int(step) != step:
            raise ValueError('invalid optimizer step: ' + keys[0])
    other = spec.get('other_tensors', [])
    if len(other) != len(set(other)) or used.intersection(other) or used.union(other) != set(tensors):
        raise ValueError('optimizer mapping does not account for every tensor')
    for a, b in spec.get('tied_pairs', []):
        if not torch.equal(tensors[a], tensors[b]):
            raise ValueError('tied tensors differ')
    return {'parameters_checked': len(groups), 'all_tensor_names_accounted_for': True}


def audit_archive(path, layouts=None, archive_sha=ARCHIVE_SHA, expected=EXPECTED):
    verified = verify(path, archive_sha, expected)
    layouts = layouts or {}
    reports = {}
    used_layouts = set()
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.endswith('.safetensors'):
                continue
            # The archive must already match a trusted SHA256; reject unreasonable sizes.
            if info.file_size > 1024**3:
                raise ValueError('tensor member exceeds audit memory limit')
            raw = z.read(info)
            tensors = load(raw)
            inv = tensor_inventory(tensors)
            layout = layouts.get(info.filename)
            checked = validate_adamw(tensors, layout) if layout is not None else None
            if layout is not None:
                used_layouts.add(info.filename)
            reports[info.filename] = {'file_sha256': hashlib.sha256(raw).hexdigest(),
                                      'tensors': inv, 'optimizer_layout': checked}
    if not reports or used_layouts != set(layouts):
        raise ValueError('no tensor files or unmatched optimizer layout names')
    return {'verified_archive': verified, 'tensor_files': reports,
            'optimizer_layouts_checked': len(used_layouts),
            'training_qualification': False,
            'note': 'Inventory is not optimizer restoration or a model-quality benchmark.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--layouts', type=Path, help='Reviewed mapping keyed by exact ZIP member names')
    a = p.parse_args()
    print(json.dumps(audit_archive(a.archive, json.loads(a.layouts.read_text()) if a.layouts else None), indent=2))
