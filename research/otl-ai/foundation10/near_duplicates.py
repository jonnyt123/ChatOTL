"""Exact threshold Jaccard join for quarantined documents; never admits training data."""
import argparse
from collections import Counter, defaultdict
import json
import re
import unicodedata
from pathlib import Path


def shingles(text, width=5):
    if width < 1:
        raise ValueError('width must be positive')
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", unicodedata.normalize('NFKC', text).lower().replace('’', "'"))
    return {tuple(words[i:i + width]) for i in range(len(words) - width + 1)}


def audit(documents, numerator=4, denominator=5):
    """documents: iterable of (unique ID, exact shingle set). Empty sets are flagged."""
    if not 0 < numerator <= denominator:
        raise ValueError('threshold must lie in (0, 1]')
    docs = list(documents)
    if len({uid for uid, _ in docs}) != len(docs):
        raise ValueError('duplicate document IDs')
    freq = Counter(s for _, ss in docs for s in ss)
    docs.sort(key=lambda x: (len(x[1]), x[0]))
    postings = defaultdict(list)
    hits, empty = [], []
    candidates = 0
    for i, (uid, ss) in enumerate(docs):
        n = len(ss)
        if not n:
            empty.append(uid)
            continue
        length = n - (numerator * n + denominator - 1) // denominator + 1
        prefix = sorted(ss, key=lambda s: (freq[s], s))[:length]
        possible = {j for s in prefix for j in postings[s]
                    if len(docs[j][1]) * denominator >= n * numerator}
        for j in sorted(possible):
            other_id, other = docs[j]
            candidates += 1
            intersection = len(ss & other)
            union = n + len(other) - intersection
            if intersection * denominator >= union * numerator:
                hits.append({'a': other_id, 'b': uid, 'intersection': intersection, 'union': union})
        for s in prefix:
            postings[s].append(i)
    return {'documents': len(docs), 'threshold': [numerator, denominator],
            'candidates_checked': candidates, 'empty_shingle_documents': empty,
            'pairs': hits, 'status': 'quarantine', 'admitted_training_tokens': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--width', type=int, default=5)
    parser.add_argument('--numerator', type=int, default=4)
    parser.add_argument('--denominator', type=int, default=5)
    args = parser.parse_args()
    def load():
        with args.input.open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                if row.get('split') != 'quarantine' or row.get('training_tokens') is not None:
                    raise ValueError('only unadmitted quarantine records allowed')
                yield row['upstream_id'], shingles(row['text'], args.width)
    print(json.dumps(audit(load(), args.numerator, args.denominator), indent=2))


if __name__ == '__main__':
    main()
