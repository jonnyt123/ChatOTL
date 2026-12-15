import unittest
from recovery76 import check
class RecoveryGate(unittest.TestCase):
    def fixture(self):
        return '\n'.join(['Traceback (most recent call last):','  File "language76.py", line 43, in main','    held,probe,schedules,scope=inputs(source,pin)','  File "language76.py", line 30, in inputs','ValueError: immutable evaluation panel','##[error]Process completed with exit code 1.'])
    def test_exact_failure(self):self.assertTrue(check(self.fixture()))
    def test_completed_arm_rejected(self):
        with self.assertRaises(ValueError):check('F76_RESULT a context_control_a 1.0\n'+self.fixture())
    def test_other_failure_rejected(self):
        with self.assertRaises(ValueError):check(self.fixture().replace('immutable evaluation panel','optimizer'))
    def test_missing_trace_rejected(self):
        with self.assertRaises(ValueError):check('ValueError: immutable evaluation panel')
