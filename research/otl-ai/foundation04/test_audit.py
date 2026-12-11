import tempfile
import unittest
from pathlib import Path
from audit import PassageIndex, audit, book_body, git_blob_sha


def raw_book(body):
    return ('\ufeffHeader\r\n*** START OF THIS PROJECT GUTENBERG EBOOK FIXTURE ***\r\n'
            + body + '\r\n*** END OF THIS PROJECT GUTENBERG EBOOK FIXTURE ***\r\nLicense').encode()


class AuditTests(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(book_body(raw_book('Example body.')), 'Example body.')
        with self.assertRaises(ValueError):
            book_body(b'No boundaries')
        with self.assertRaises(ValueError):
            book_body(raw_book('*** START OF THE PROJECT GUTENBERG EBOOK DUP ***'))

    def test_passage_overlap_all_offsets(self):
        reference = [f'word{i}' for i in range(100)]
        idx = PassageIndex(':memory:')
        try:
            idx.add('eval-1', 'validation', ' '.join(reference))
            for offset in range(8):
                excerpt = 'intro ' + ' '.join(reference[offset:offset+39]) + ' ending'
                self.assertEqual(idx.matches(excerpt.upper()), [('eval-1', 'validation')])
            self.assertEqual(idx.matches('unrelated ' * 100), [])
        finally:
            idx.close()

    def test_audit_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'book.txt'
            raw = raw_book('A small example book.')
            p.write_bytes(raw)
            h = git_blob_sha(raw)
            m = {'records':[{'stored_path':'repo/book.txt','stored_blob':h,'source_blob':h,'id':1}]}
            result = audit(m,d)
            self.assertEqual(result['books'][0]['body_words'], 4)
            self.assertEqual(result['admitted_tokens'], 0)
            self.assertFalse(result['reference_check_performed'])
            p.write_bytes(raw+b'corrupt')
            with self.assertRaises(ValueError):
                audit(m,d)

if __name__ == '__main__':
    unittest.main()
