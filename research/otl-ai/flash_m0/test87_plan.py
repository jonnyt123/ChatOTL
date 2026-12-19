import unittest
import plan87
import corpus86


class Schedule(unittest.TestCase):
    def test_layout(self):
        for seed in 'ab':
            rows = plan87.schedule(seed)
            self.assertEqual(len(rows),1200)
            self.assertEqual(len({i for row in rows for i in row}),19200)
            self.assertNotEqual(rows,corpus86.schedule(seed))
            self.assertEqual(sorted(i for row in rows for i in row[:3]),list(range(16800,20400)))
            self.assertEqual(sorted(i for row in rows for i in row[10:14]),list(range(12000,16800)))
            for row in rows:
                self.assertEqual(len(row),16)
                self.assertEqual(row[:3],list(range(row[0],row[0]+3)))
                self.assertEqual(row[0]%3,0)
                self.assertTrue(all(0<=i<12000 for i in row[3:10]))
                self.assertTrue(all(20400<=i<25520 for i in row[14:]))
