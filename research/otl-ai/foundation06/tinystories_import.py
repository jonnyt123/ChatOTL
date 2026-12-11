"""Import immutable official TinyStories plaintext into quarantine, offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import unicodedata

REVISION = 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
BASE = 'https://huggingface.co/datasets/roneneldan/TinyStories'
FILES = {
    'train': ('TinyStories-train.txt', 'c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f'),
    'validation': ('TinyStories-valid.txt', '94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4'),
}
SEPARATOR = '<|endoftext|>'


def stories(stream, chunk_size=65536, max_chars=100000):
    pending = ''
    ordinal = 0
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        pending += chunk
        parts = pending.split(SEPARATOR)
        pending = parts.pop()
        for part in parts:
            if len(part) > max_chars:
                raise ValueError('oversized story')
            if part.strip():
                yield ordinal, part.strip()
            ordinal += 1
        if len(pending) > max_chars + len(SEPARATOR):
            raise ValueError('missing delimiter or oversized story')
    if pending.strip():
        if len(pending) > max_chars:
            raise ValueError('oversized final story')
        yield ordinal, pending.strip()


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def export(source, output, split, limit, expected_sha=None):
    if split not in FILES or limit < 1:
        raise ValueError('invalid source split or limit')
    filename, published_sha = FILES[split]
    expected = expected_sha if expected_sha is not None else published_sha
    source, output = Path(source), Path(output)
    if output.exists() or source.resolve() == output.resolve():
        raise FileExistsError(output)
    count = duplicates = 0
    with source.open('rb') as raw:
        if digest(raw) != expected:
            raise ValueError('source SHA256 mismatch')
        raw.seek(0)
        import io
        reader = io.TextIOWrapper(raw, encoding='utf-8', errors='strict', newline=None)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            partial = Path(temp) / 'rows.jsonl'
            with sqlite3.connect(Path(temp) / 'dedup.sqlite') as db, partial.open('x', encoding='utf-8') as out:
                db.execute('CREATE TABLE seen (hash TEXT PRIMARY KEY) WITHOUT ROWID')
                for ordinal, story in stories(reader):
                    normalized = ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', story).casefold()))
                    if not normalized:
                        continue
                    key = hashlib.sha256(normalized.encode()).hexdigest()
                    if not db.execute('INSERT OR IGNORE INTO seen VALUES (?)', (key,)).rowcount:
                        duplicates += 1
                        continue
                    row = dict(text=story, source='tinystories', upstream_split=split,
                               upstream_id=f'{split}:{ordinal}', revision=REVISION,
                               url=f'{BASE}/blob/{REVISION}/{filename}', source_sha256=expected,
                               rights_evidence=f'{BASE}/blob/{REVISION}/README.md',
                               license='CDLA-Sharing-1.0', synthetic=True, split='quarantine',
                               normalized_sha256=key)
                    out.write(json.dumps(row, ensure_ascii=False) + '\n')
                    count += 1
                    if count == limit:
                        break
                if not count:
                    raise ValueError('no stories found')
                out.flush()
                os.fsync(out.fileno())
                # Recheck the same open file after parsing before publishing.
                reader.detach()
                raw.seek(0)
                if digest(raw) != expected:
                    raise ValueError('source changed during import')
                os.link(partial, output)
    return {'source_sha256': expected, 'upstream_split': split, 'quarantined_documents': count,
            'exact_duplicates_skipped': duplicates, 'admitted_training_tokens': 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=FILES)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--limit', type=int, required=True)
    a = p.parse_args()
    print(json.dumps(export(a.source, a.output, a.split, a.limit), indent=2))


if __name__ == '__main__':
    main()
