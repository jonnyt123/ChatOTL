import unittest,tempfile,pathlib,hashlib
import corpus67 as c
class Corpus67(unittest.TestCase):
    def row(self,source,split,i,label,a=None,b=None,group=''):
        return dict(source=source,split=split,index=i,id=str(i),group=group,label=label,a=a or f'{source} {split} premise {i}',b=b or f'{source} {split} hypothesis {i}')
    def test_normalization(self):
        self.assertEqual(c.sentkey('  ＴＥＳＴ  word '),c.sentkey('test word'))
        a=self.row('snli','train',0,0);b=dict(a,a=a['b'],b=a['a'])
        self.assertEqual(c.pairkey(a),c.pairkey(b))
    def test_deterministic(self):
        rows=[self.row('snli','train',i,i%3) for i in range(30)]
        a,_=c.select(iter(rows),'snli','train',set(),set(),3)
        b,_=c.select(iter(rows),'snli','train',set(),set(),3)
        self.assertEqual(a,b);self.assertEqual([z['label'] for z in a],[0]*3+[1]*3+[2]*3)
    def test_full_quarantine(self):
        data={(s,t):[self.row(s,t,i,i%len(c.LABELS[s])) for i in range(30)] for s in c.LABELS for t in ('train','validation','test')}
        data['snli','test'].append(self.row('snli','test',99,-1,a='a quarantined sentence',group='held-image'))
        data['snli','train'] += [self.row('snli','train',99,0,a='A QUARANTINED SENTENCE'),self.row('snli','train',100,0,group='held-image')]
        data['paws','train'].append(self.row('paws','train',101,0,a='a quarantined sentence'))
        a,counts=c.build(lambda s,t:iter(data[s,t]),set(),dict(train=3,validation=2,test=2))
        self.assertEqual(counts['snli/train']['quarantined'],2)
        self.assertEqual(counts['paws/train']['quarantined'],1)
        self.assertEqual(len(a['snli/train']),9)
    def test_historical(self):
        rows=[self.row('snli','train',i,i%3) for i in range(30)]
        a,counts=c.select(iter(rows),'snli','train',{c.sentkey(rows[0]['a'])},set(),3)
        self.assertEqual(counts['quarantined'],1);self.assertNotIn(rows[0],a)
    def test_fail_closed(self):
        with self.assertRaises(ValueError):c.select(iter([]),'paws','test',set(),set(),1)
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'source';p.write_bytes(b'bad')
            with self.assertRaises(ValueError):c.fetch('https://invalid.invalid','0'*64,p,10)
    def test_no_text_in_manifest(self):
        row=self.row('snli','train',0,0);m=c.row_manifest(row)
        self.assertNotIn('a',m);self.assertNotIn('b',m)
        self.assertEqual(m['raw_pair_sha256'],hashlib.sha256(c.canonical([row['a'],row['b']])).hexdigest())
if __name__=='__main__':unittest.main()
