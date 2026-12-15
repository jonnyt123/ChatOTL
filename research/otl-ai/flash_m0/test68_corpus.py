import unittest
import corpus68 as c
class Corpus68(unittest.TestCase):
    def row(self,source,split,i,label,genre='',group='',a=None):
        return dict(source=source,split=split,index=i,id=str(i),group=group,genre=genre,label=label,a=a or f'{source} {split} {genre} premise {i}',b=f'{source} {split} {genre} hypothesis {i}')
    def test_genres(self):
        rows=[self.row('mnli','train',i,i%3,'government') for i in range(30)]+[self.row('mnli','train',100,0,'fiction')]
        a,n=c.pick(iter(rows),3,2,set(),set(),('government',))
        self.assertEqual(len(a),6);self.assertEqual(n['genre_or_label'],1)
        self.assertTrue(all(z['genre']=='government' for z in a))
    def test_quarantine(self):
        rows=[self.row('mnli','train',i,i%3,'government') for i in range(30)]
        rows += [self.row('mnli','train',100,0,'government',a='blocked sentence'),self.row('mnli','train',101,0,'government',group='held')]
        a,n=c.pick(iter(rows),3,2,{c.c.sentkey('Blocked sentence')},{('mnli','held')},('government',))
        self.assertEqual(n['quarantined'],2)
        self.assertEqual(len(a),6)
    def test_determinism(self):
        rows=[self.row('hans','test',i,i%2) for i in range(30)]
        self.assertEqual(c.pick(iter(rows),2,3,set(),set()),c.pick(iter(rows),2,3,set(),set()))
    def test_fail_closed(self):
        with self.assertRaises(ValueError):c.pick(iter([]),3,1,set(),set(),('government',))
    def test_no_dialogue_genres(self):
        self.assertFalse(any(set(g)&{'fiction','telephone','facetoface','letters'} for g in c.GENRES.values()))
if __name__=='__main__':unittest.main()
