"""Verify and import the pinned CDLA-Sharing-1.0 TinyStories teaching subset.

Network is opt-in. No authentication, paid APIs, or automatic training admission.
All three splits and per-document provenance are checked before atomic publication.
"""
import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).with_name('tinystories-subset.json')
WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return ' '.join(WORDS.findall(unicodedata.normalize('NFKC', text).lower().replace('’', "'")))


def names(split):
    if split not in ('train', 'dev', 'test'):
        raise ValueError('invalid split')
    return f'tinystories-{split}.txt', f'provenance/tinystories-{split}.jsonl'


def fetch(root, manifest):
    base = 'https://raw.githubusercontent.com/{repository}/{revision}/{directory}/'.format(**manifest)
    for spec in manifest['splits']:
        for name, expected, limit in zip(names(spec['split']), (spec['sha256'], spec['provenance_sha256']), (spec['bytes'], 8_000_000)):
            dest = root / name
            if dest.exists():
                if sha(dest.read_bytes()) != expected:
                    raise ValueError(f'existing file checksum mismatch: {name}')
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=dest.parent)
            try:
                with os.fdopen(fd, 'wb') as f, urllib.request.urlopen(base + name, timeout=90) as response:
                    digest = hashlib.sha256()
                    count = 0
                    for chunk in iter(lambda: response.read(65536), b''):
                        count += len(chunk)
                        if count > limit:
                            raise ValueError(f'download exceeds bound: {name}')
                        digest.update(chunk)
                        f.write(chunk)
                    if digest.hexdigest() != expected:
                        raise ValueError(f'download checksum mismatch: {name}')
                    f.flush()
                    os.fsync(f.fileno())
                os.link(tmp, dest)
            finally:
                Path(tmp).unlink(missing_ok=True)


def import_all(root, output, manifest):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if {s['split'] for s in manifest['splits']} != {'train', 'dev', 'test'} or len(manifest['splits']) != 3:
        raise ValueError('exactly three named splits required')
    output.parent.mkdir(parents=True, exist_ok=True)
    seen_text, seen_upstream = set(), set()
    reports = {}
    fd, tmp = tempfile.mkstemp(dir=output.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as out:
            for spec in sorted(manifest['splits'], key=lambda s: ('dev', 'test', 'train').index(s['split'])):
                split = spec['split']
                text_name, provenance_name = names(split)
                raw, prov = (root / text_name).read_bytes(), (root / provenance_name).read_bytes()
                if len(raw) != spec['bytes'] or sha(raw) != spec['sha256'] or sha(prov) != spec['provenance_sha256']:
                    raise ValueError(f'pinned file integrity failure: {split}')
                docs = re.split(r'\n\s*\n', raw.decode('utf-8').strip())
                rows = [json.loads(line) for line in prov.decode('utf-8').splitlines() if line.strip()]
                if len(docs) != spec['documents'] or len(rows) != len(docs):
                    raise ValueError(f'document/provenance count mismatch: {split}')
                words = 0
                for i, (text, row) in enumerate(zip(docs, rows)):
                    data = text.encode('utf-8')
                    if sha(data) != row['text_sha256'] or len(data) != row['text_bytes']:
                        raise ValueError(f'document integrity failure: {split}:{i}')
                    expected_file = f"tinystories/TinyStoriesV2-GPT4-{spec['upstream_split']}.txt"
                    if row['file'] != expected_file or type(row['document_index']) is not int or row['document_index'] < 0:
                        raise ValueError(f'upstream provenance failure: {split}:{i}')
                    key = (row['file'], row['document_index'])
                    norm = normalized(text)
                    if not norm:
                        raise ValueError('empty normalized story')
                    digest = sha(norm.encode())
                    if key in seen_upstream or digest in seen_text:
                        raise ValueError(f'duplicate document or source ID: {split}:{i}')
                    seen_upstream.add(key)
                    seen_text.add(digest)
                    words += len(norm.split())
                    item = {'text': text, 'source': 'tinystories-v2-course-subset', 'url': manifest['source_readme'],
                            'license': manifest['license'], 'rights_evidence': manifest['license_url'],
                            'revision': manifest['revision'], 'upstream_id': f'{key[0]}:{key[1]}',
                            'upstream_provenance': row, 'split': 'quarantine', 'proposed_split': 'validation' if split == 'dev' else split,
                            'source_split': split, 'synthetic': True, 'training_tokens': None}
                    out.write(json.dumps(item, ensure_ascii=False) + '\n')
                if 'normalized_words' in spec and words != spec['normalized_words']:
                    raise ValueError(f'normalized word count mismatch: {split}')
                reports[split] = {'documents': len(docs), 'normalized_words': words}
            out.flush()
            os.fsync(out.fileno())
        os.link(tmp, output)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return {'status': 'quarantine', 'splits': reports, 'admitted_training_tokens': 0,
            'original_corpus_checked': False, 'note': 'Verify old corpus and actual tokenizer before admission.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source_directory', type=Path)
    p.add_argument('output_jsonl', type=Path)
    p.add_argument('--download', action='store_true', help='Explicitly fetch public pinned files using ordinary HTTPS')
    a = p.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if a.download:
        fetch(a.source_directory, manifest)
    print(json.dumps(import_all(a.source_directory, a.output_jsonl, manifest), indent=2))


if __name__ == '__main__':
    main()
