"""Remove the pinned TinyStories leak without authorizing training admission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

COUNTS = {'train': 12352, 'dev': 1235, 'test': 1276}
TRAIN_ID = 'tinystories/TinyStoriesV2-GPT4-train.txt:569570'
TEST_ID = 'tinystories/TinyStoriesV2-GPT4-valid.txt:7908'
TRAIN_SHA = 'b715f2a8524cbdb312411e2d030b770ad7448398c7c5847d1726d54e3906ef1b'
TEST_SHA = 'eb8223d2737ba6fb1d2be9da0eda4ce32b33ac9091bca14bd8ebeefe363266c1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return ' '.join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", unicodedata.normalize('NFKC', text).lower().replace('’', "'")))


def longest_overlap(a, b):
    a, b = a.split(), b.split()
    prev, best = [0] * (len(b) + 1), 0
    for word in a:
        curr = [0] * (len(b) + 1)
        for j, other in enumerate(b, 1):
            if word == other:
                curr[j] = prev[j - 1] + 1
                best = max(best, curr[j])
        prev = curr
    return best


def filter_quarantine(source, output, *, counts=COUNTS, train_sha=TRAIN_SHA, test_sha=TEST_SHA, overlap=33):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen_ids, seen_text, found = set(), set(), {}
    actual = dict.fromkeys(counts, 0)
    in_hash, out_hash = hashlib.sha256(), hashlib.sha256()
    fd, temp = tempfile.mkstemp(dir=output.parent)
    try:
        with source.open('rb') as inp, os.fdopen(fd, 'wb') as out:
            for line in inp:
                in_hash.update(line)
                row = json.loads(line)
                split, uid = row['source_split'], row['upstream_id']
                prov, text = row['upstream_provenance'], row['text']
                data = text.encode('utf-8')
                expected_file = 'tinystories/TinyStoriesV2-GPT4-' + ('train' if split == 'train' else 'valid') + '.txt'
                if (split not in actual or row['split'] != 'quarantine' or row['training_tokens'] is not None
                        or row['source'] != 'tinystories-v2-course-subset' or prov['file'] != expected_file
                        or type(prov['document_index']) is not int or prov['document_index'] < 0
                        or uid != f"{prov['file']}:{prov['document_index']}"
                        or sha(data) != prov['text_sha256'] or len(data) != prov['text_bytes']):
                    raise ValueError('invalid quarantine record or provenance')
                norm = normalized(text)
                digest = sha(norm.encode('utf-8'))
                if not norm or uid in seen_ids or digest in seen_text:
                    raise ValueError('empty or duplicate document')
                seen_ids.add(uid)
                seen_text.add(digest)
                actual[split] += 1
                if uid in (TRAIN_ID, TEST_ID):
                    expected_split, expected_sha = ('train', train_sha) if uid == TRAIN_ID else ('test', test_sha)
                    if split != expected_split or sha(data) != expected_sha:
                        raise ValueError('pinned exclusion identity mismatch')
                    found[uid] = norm
                if uid == TRAIN_ID:
                    continue
                out.write(line)
                out_hash.update(line)
            if actual != counts or set(found) != {TRAIN_ID, TEST_ID}:
                raise ValueError('incomplete pinned corpus')
            measured = longest_overlap(found[TRAIN_ID], found[TEST_ID])
            if measured != overlap:
                raise ValueError('pinned overlap mismatch')
            out.flush()
            os.fsync(out.fileno())
        os.link(temp, output)
    finally:
        Path(temp).unlink(missing_ok=True)
    retained = dict(actual)
    retained['train'] -= 1
    return {'status': 'quarantine', 'input_sha256': in_hash.hexdigest(), 'output_sha256': out_hash.hexdigest(),
            'input_counts': actual, 'retained_counts': retained, 'excluded_upstream_id': TRAIN_ID,
            'heldout_upstream_id': TEST_ID, 'overlap_words': measured, 'admitted_training_tokens': 0,
            'full_leakage_audit_complete': False, 'near_duplicate_audit_complete': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(filter_quarantine(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
