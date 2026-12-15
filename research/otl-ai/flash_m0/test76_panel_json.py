"""Verify exact JSON roundtrip of immutable evaluation panel, without training."""
import json
import unittest

class Panel76JSON(unittest.TestCase):
    def test_label_key_roundtrip(self):
        counts={0:120,1:120,2:120}
        canonical={str(k):v for k,v in counts.items()}
        self.assertEqual(canonical,json.loads(json.dumps(counts)))
        self.assertEqual(canonical,json.loads(json.dumps(canonical)))
    def test_changed_identity_rejected(self):
        a={'label_counts':{'0':120,'1':120,'2':120},'identities':[{'index':1,'label':0}]}
        b=json.loads(json.dumps(a))
        b['identities'][0]['index']=2
        self.assertNotEqual(a,b)
