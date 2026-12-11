"""Reconstruct the pinned Foundation08 corpus from Git chunks, offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def git_blob_sha(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def restore(root, destination):
    root = Path(root).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((root / 'chunk-manifest.json').read_text())
    expected = {f'{p}tinystories-{s}.{e}' for s in ('train','dev','test')
                for p,e in (('', 'txt'), ('provenance/', 'jsonl'))}
    files = manifest['files']
    if len(files) != 6 or {f['name'] for f in files} != expected:
        raise ValueError('invalid source file inventory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.restore-', dir=destination.parent))
    try:
        reports = {}
        for f in files:
            name = f['name']
            dest = temp / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            parts = f['parts']
            if not parts:
                raise ValueError('empty parts')
            sha = hashlib.sha256()
            length = 0
            with dest.open('xb') as out:
                for i, part in enumerate(parts):
                    expected_path = f'data/{name}.part{i:03d}'
                    if part['path'] != expected_path:
                        raise ValueError('invalid chunk order or path')
                    source = (root / expected_path).resolve()
                    if not source.is_relative_to(root):
                        raise ValueError('chunk path escapes root')
                    data = source.read_bytes()
                    if git_blob_sha(data) != part['sha']:
                        raise ValueError(f'chunk hash mismatch: {expected_path}')
                    sha.update(data)
                    length += len(data)
                    out.write(data)
                out.flush()
                os.fsync(out.fileno())
            if sha.hexdigest() != f['sha256'] or git_blob_sha(dest.read_bytes()) != f['source_blob']:
                raise ValueError(f'source hash mismatch: {name}')
            reports[name] = {'bytes': length, 'sha256': sha.hexdigest()}
        # Reserve the destination with exclusive mkdir; do not overwrite any prior output.
        # Move all verified files as one directory rename into the reserved empty directory.
        destination.mkdir()
        try:
            os.replace(temp, destination)
        except BaseException:
            destination.rmdir()
            raise
        return {'status': 'quarantine', 'files': reports, 'admitted_training_tokens': 0}
    finally:
        if temp.exists():
            shutil.rmtree(temp)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('foundation08_directory', type=Path)
    p.add_argument('output_directory', type=Path)
    a = p.parse_args()
    print(json.dumps(restore(a.foundation08_directory, a.output_directory), indent=2))
