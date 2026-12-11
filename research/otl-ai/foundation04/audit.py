"""Audit pinned raw book bytes, with a disk-backed cross-split passage index.
No network, model weights, paid services, or automatic training admission.
"""
import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

START = re.compile(r'^\*{3}\s*START OF (?:THIS |THE )?PROJECT GUTENBERG EBOOK[^\n]*\*{3}[ \t]*$', re.I | re.M)
END = re.compile(r'^\*{3}\s*END OF (?:THIS |THE )?PROJECT GUTENBERG EBOOK[^\n]*\*{3}[ \t]*$', re.I | re.M)
WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def git_blob_sha(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


def book_body(raw):
    text = raw.decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')
    starts, ends = list(START.finditer(text)), list(END.finditer(text))
    if len(starts) != 1 or len(ends) != 1 or starts[0].end() >= ends[0].start():
        raise ValueError('missing, duplicated or reversed Gutenberg boundaries')
    body = text[starts[0].end():ends[0].start()].strip()
    if not body:
        raise ValueError('empty body')
    return body


def normalized_words(text):
    return WORDS.findall(unicodedata.normalize('NFKC', text).casefold().replace('’', "'"))


def windows(text, width=32, stride=1):
    words = normalized_words(text)
    for i in range(0, len(words) - width + 1, stride):
        yield hashlib.sha256(' '.join(words[i:i + width]).encode()).digest()


class PassageIndex:
    """Reference windows every 8 words, candidate windows every word.
    Detects normalized exact contiguous overlaps >=39 words (32+8-1).
    This is not semantic or approximate plagiarism detection.
    """
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript('''CREATE TABLE IF NOT EXISTS passages (
            digest BLOB NOT NULL, doc TEXT NOT NULL, split TEXT NOT NULL,
            PRIMARY KEY(digest,doc,split)) WITHOUT ROWID;''')

    def add(self, document_id, split, text):
        if split not in ('train', 'validation', 'test') or not document_id:
            raise ValueError('reference ID and split required')
        with self.db:
            self.db.executemany('INSERT OR IGNORE INTO passages VALUES (?,?,?)',
                                ((h, document_id, split) for h in windows(text, stride=8)))

    def matches(self, text):
        hits = set()
        for h in windows(text):
            hits.update(self.db.execute('SELECT doc,split FROM passages WHERE digest=?', (h,)))
        return sorted(hits)

    def close(self):
        self.db.close()


def audit(manifest, root, index=None):
    output = []
    seen = set()
    for item in manifest['records']:
        name = Path(item['stored_path']).name
        path = Path(root) / name
        raw = path.read_bytes()
        sha = git_blob_sha(raw)
        if sha != item['stored_blob'] or sha != item['source_blob']:
            raise ValueError(f'{name}: source blob mismatch')
        if sha in seen:
            raise ValueError(f'{name}: duplicate source blob')
        seen.add(sha)
        body = book_body(raw)
        matches = index.matches(body) if index is not None else None
        output.append({'book_id': item['id'], 'git_blob_sha': sha,
                       'raw_sha256': hashlib.sha256(raw).hexdigest(),
                       'body_words': len(WORDS.findall(body)),
                       'reference_matches': matches,
                       'status': 'quarantine', 'training_tokens': None})
    return {'books': output, 'admitted_documents': 0, 'admitted_tokens': 0,
            'reference_check_performed': index is not None,
            'note': 'No automatic admission: verify complete prior corpus, rights and tokenizer first.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('raw_dir', type=Path)
    p.add_argument('--references', type=Path, help='Recovered prior corpus JSONL: document_id, split, text. Must include all existing splits.')
    p.add_argument('--index', type=Path, help='New SQLite path; never reuse an incomplete index.')
    a = p.parse_args()
    if bool(a.references) != bool(a.index):
        p.error('provide both --references and --index, or neither')
    idx = None
    try:
        if a.references:
            if a.index.exists():
                raise FileExistsError(a.index)
            idx = PassageIndex(a.index)
            counts = {}
            with a.references.open(encoding='utf-8') as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    idx.add(row['document_id'], row['split'], row['text'])
                    counts[row['split']] = counts.get(row['split'], 0) + 1
            if not counts.get('train') or not (counts.get('validation') or counts.get('test')):
                raise ValueError('reference corpus lacks training or evaluation split')
        result = audit(json.loads(a.manifest.read_text(encoding='utf-8')), a.raw_dir, idx)
        if idx:
            result['reference_counts'] = counts
        print(json.dumps(result, indent=2))
    finally:
        if idx:
            idx.close()

if __name__ == '__main__':
    main()
