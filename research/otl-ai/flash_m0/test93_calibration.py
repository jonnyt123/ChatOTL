import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from calibrate93 import fit,predict
from audit93 import decision,compare


class Calibration(unittest.TestCase):
    def test_high_only(self):
        z=[(-1.,-.9,-2.)]*3
        self.assertEqual(predict(z,[0,1,1],20),[1,0,0])
        self.assertEqual(predict(z,[0,1,1],20),[decision(v,h,20) for v,h in zip(z,[0,1,1])])

    def test_reject_test_input(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/'test.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'validation-only'):
                fit(p)

    def test_tie_and_paired(self):
        self.assertEqual(decision((0.,0.,0.),1,0),0)
        self.assertEqual(decision((-1.,0.,0.),0,100),1)
        report=compare([0,1,2],[1,1,1],[0,0,2],[1,1,2],True)
        self.assertEqual(report['change'],{'fixed':1,'lost':1,'delta':0})
