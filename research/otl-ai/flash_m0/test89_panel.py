from unittest import TestCase
from panel89 import c,select,split
from test85_corpus import sample


class Panel(TestCase):
    def test_quarantine(self):
        rows = [sample(i,'image',i) for i in range(3)]
        def collect(keys=set(),groups=set()):
            return select(rows,keys,groups)[split('image')]
        self.assertEqual(collect(),rows)
        self.assertFalse(collect(c.keys(rows[2])))
        self.assertFalse(collect(groups={c.groupkey(rows[0])}))

    def test_image_and_sentence_reuse(self):
        a = [sample(i,'first',i) for i in range(3)]
        b = [sample(i+10,'second',i) for i in range(3)]
        b[2]['b']=a[0]['b']
        result = select(a+a+b,set(),set())
        self.assertEqual(sum(map(len,result.values())),3)

    def test_wrong_split(self):
        with self.assertRaises(ValueError):
            select([dict(sample(0,'x'),split='test')],set(),set())
