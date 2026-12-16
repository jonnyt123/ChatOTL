import unittest
from route80 import select


class Routing(unittest.TestCase):
    clauses = ['The dog is chasing the cat.', 'The cat is not watching the dog.']

    def test_direction(self):
        self.assertIsNone(select(self.clauses,'The cat is chasing the dog.'))

    def test_polarity_independent(self):
        for word in ('','not '):
            self.assertEqual(select(self.clauses,'The dog is '+word+'chasing the cat.'),0)

    def test_passive(self):
        self.assertEqual(select(self.clauses,'The dog is being watched by the cat.'),1)

    def test_ambiguous(self):
        self.assertIsNone(select(self.clauses*2,self.clauses[0]))

    def test_unsupported(self):
        self.assertIsNone(select(self.clauses,'Someone is watching a dog.'))

    def test_other_predicate(self):
        self.assertIsNone(select(self.clauses,'The dog is watching the cat.'))
