import json
import pathlib
import tempfile
import unittest
import verify70 as v


class AuditTests(unittest.TestCase):
    def test_replay_boundary(self):
        self.assertRaises(ValueError,v.exposures,[[]]*5999+[[0]],[],{})

    def test_hans_trace(self):
        row=dict(source='hans',split='test',a='a',b='b',label=0,index=0)
        records=[[['hans',0,y] for y in (0,1,2,0,1,2,0,1)]]*6000
        self.assertRaisesRegex(ValueError,'trace identity',v.exposures,records,[[row]*8],{})

    def test_identity(self):
        p=dict(agreement=32,max_delta=0.,nll=1.,predictions=[[3,1,1]])
        self.assertRaises(ValueError,v.check_outputs,p,[[4,1,1]],1.,0.)

    def test_tolerance(self):
        p=dict(agreement=32,max_delta=0.,nll=1.,predictions=[[3,1,1]])
        v.check_outputs(p,p['predictions'],1.,2e-5)
        for nll,d in [(1.,2.01e-5),(1.000021,0.),(float('nan'),0.)]:
            self.assertRaises(ValueError,v.check_outputs,p,p['predictions'],nll,d)

    def test_paired(self):
        preds={arm:{k:[[0,1,1 if arm.startswith('context') else 0]] for k in v.PANELS}
               for arm in [*v.data.ARMS,'f69_context_ce','f69_context_margin']}
        c=v.compare(preds)
        self.assertEqual(c['lexical_split to context_split']['paws/crossing_test']['net'],1)
        self.assertEqual(c['context_ce to context_split']['snli/test']['net'],0)

    def test_ledger_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=pathlib.Path(folder)
            db=v.l.prev.old.l.ledger_open(root/'ledger.sqlite')
            for arm in v.data.ARMS:
                db.execute('insert into work values(?,?,?,?,?,?)',(arm,5980,20,12288000,2.,'complete'))
            db.commit()
            db.row_factory=v.sqlite3.Row
            ledger=[dict(z) for z in db.execute('select * from work order by arm')]
            db.close()
            path=root/'ledger.json'
            path.write_text(json.dumps(ledger))
            self.assertEqual(v.ledger_check(root),ledger)
            ledger[0]['positions']-=1
            path.write_text(json.dumps(ledger))
            self.assertRaises(ValueError,v.ledger_check,root)
