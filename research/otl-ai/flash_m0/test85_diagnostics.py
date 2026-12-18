import unittest
from diagnostics85 import transitions


class Transitions(unittest.TestCase):
    def test_directions(self):
        r = transitions('11112222','11111111','01120221','10212012')
        for row in r.values():
            self.assertEqual(list(row.values()),[1,1,1,1])

    def test_exclusions(self):
        r = transitions('0112','1011','0011','1100')
        self.assertEqual(sum(sum(z.values()) for z in r.values()),1)
        self.assertEqual(r['neutral']['lost_to_entail'],1)
