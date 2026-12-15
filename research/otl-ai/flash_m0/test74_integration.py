"""Schema-only integration tests using immutable F73 evidence.

No F74 training result is manufactured or retained by these tests. The F73
contrast arms are aliased solely to exercise the F74 reconciliation schema.
"""
import copy
import json
import pathlib
import unittest
import analyze74 as l

ROOT=pathlib.Path(__file__).resolve().parent.parent
class HistoricalFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent=json.loads((ROOT/'foundation73/result.json').read_bytes())

    def fixture(self):
        p=self.parent
        aliases={'context_control_a':'context_control_a','context_control_b':'context_control_b',
                 'context_wide_a':'context_contrast_a','context_wide_b':'context_contrast_b'}
        scope=copy.deepcopy(p['scope'])
        scope.update(schema='F74-mixed-receptive-field-v1',parent=l.PARENT,parent_audit=l.PARENT_AUDIT,
                     parent_closure=l.PARENT_CLOSURE,seeds=l.SEEDS,
                     objectives={'control':'F71 binding','wide':'F71 binding'},
                     architecture={'control':'64 contiguous five-token channels','wide':'32 contiguous five-token channels + 32 dilation-two five-tap channels spanning nine tokens'},
                     parameters=329977)
        scope['work']['arms']=list(l.ARMS)
        current={a:copy.deepcopy(p['reports'][b]) for a,b in aliases.items()}
        ledger=[dict(row,arm=a) for a,b in aliases.items() for row in p['learning']['ledger'] if row['arm']==b]
        paired={}
        for suffix in ('a','b'):
            before='context_control_'+suffix
            after='context_wide_'+suffix
            value=p['paired'][before+' to context_contrast_'+suffix]
            paired[before+' to '+after]=copy.deepcopy(value)
            paired['f73_'+before+' to '+after]=copy.deepcopy(value)
        # Placeholder hashes are accepted only inside this test fixture.
        hashes={'manifest.json':l.CORPUS,**{str(i):'0'*64 for i in range(24)}}
        return dict(optimizer_updates=0,training_admission=0,promotion=False,retained_commit='0'*40,
                    scope=scope,hashes=hashes,ledger=ledger,exposure=copy.deepcopy(p['audit']['exposure']),
                    reports=current,frozen73=copy.deepcopy(p['reports']),paired=paired)

    def test_entire_schema(self):
        result=l.analyze(self.fixture(),self.parent)
        self.assertEqual(result['charged_positions'],49152000)
        self.assertEqual(result['fresh_count'],360)
        self.assertEqual(result['replicated_effects']['pooled_nli']['seed_a'],-41)
        self.assertEqual(result['replicated_effects']['pooled_nli']['seed_b'],1)
        self.assertEqual(result['prior_panel_best']['snli/fresh73_dev'],225)
        self.assertEqual(result['prior_panel_best']['snli/test'],372)
        self.assertFalse(result['promotion'])

    def test_reject_changed_fresh_identity(self):
        a=self.fixture()
        a['scope']['fresh']['identities'][0]['id']='changed'
        a['scope']['fresh']['digest']=l.digest(a['scope']['fresh']['identities'])
        with self.assertRaisesRegex(ValueError,'historical panel identity'):
            l.analyze(a,self.parent)

    def test_reject_mismatched_control(self):
        a=self.fixture()
        a['reports']['context_control_a']['panels']['snli/test']['prediction_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'control reproduction'):
            l.analyze(a,self.parent)

    def test_reject_changed_supervision(self):
        a=self.fixture()
        a['scope']['traces']['bind']='0'*64
        with self.assertRaisesRegex(ValueError,'matched supervision'):
            l.analyze(a,self.parent)

    def test_reject_budget_overrun(self):
        a=self.fixture()
        a['ledger'][0]['positions']+=1
        with self.assertRaisesRegex(ValueError,'ledger limits'):
            l.analyze(a,self.parent)
