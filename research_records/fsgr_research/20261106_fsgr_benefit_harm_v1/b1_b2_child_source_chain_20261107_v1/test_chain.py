import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import child_authority as a
import canonical_config as c
import dependency_graph as g

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.d=Path(self.tmp.name)
        self.serializer=self.d/'serializer.py';self.serializer.write_text('serializer')
        self.c=self.d/'c.py';self.c.write_text('c provider');self.nz=self.d/'nz.py';self.nz.write_text('nz provider');self.base=self.d/'trainer.py';self.base.write_text('trainer')
        self.source=self.d/'source.json';source={'status':'SOURCE_IDENTITY_CANDIDATE_NOT_EXECUTION_RELEASE','providers':{'C':{'path':str(self.c),'sha256':sha(self.c)},'NZ':{'path':str(self.nz),'sha256':sha(self.nz)}},'trainer':{'path':str(self.base),'sha256':sha(self.base)}};self.source.write_text(json.dumps(source))
        self.row=self.d/'row';pins={str(p):sha(p) for p in (self.serializer,self.source,self.c,self.nz,self.base)};self.row.write_text(json.dumps({'status':'FROZEN_B2_SCIENTIFIC','phase':'B2','source_and_input_sha256':pins}))
        self.receipt=self.d/'receipt';self.receipt.write_text(json.dumps({'decision':'PASS_B2_CORRECTNESS_RELEASE_FIXED_ARRAY','spec_sha256':sha(self.row)}))
        patches=[patch.object(a,'SERIALIZER',self.serializer),patch.object(a,'SOURCE_SPEC',self.source),patch.object(c,'SPEC_PATH',self.source),patch.object(a,'MASTER_RECEIPT_SHA256',sha(self.receipt)),patch.object(a,'EXECUTION_BLOCKED',False)]
        for p in patches:p.start();self.addCleanup(p.stop)
    def test_chain_and_transient_context(self):
        with a.verified_child_context(self.receipt,self.row):
            with c.source_authority():self.assertEqual(a.require_verified_source_spec(self.source),self.source.read_bytes())
        with self.assertRaises(RuntimeError):a.require_verified_source_spec(self.source)
    def test_spoofed_receipt_and_row(self):
        with self.assertRaises(ValueError):a.verify(self.row,self.row)
        self.row.write_text('{}')
        with self.assertRaises(ValueError):a.verify(self.receipt,self.row)
    def test_core_or_spec_mutation(self):
        with a.verified_child_context(self.receipt,self.row):
            self.serializer.write_text('changed')
            with self.assertRaises(ValueError):a.require_verified_source_spec(self.source)
        self.serializer.write_text('serializer');self.source.write_text('{}')
        with self.assertRaises(ValueError):a.verify(self.receipt,self.row)
    def test_unapproved_source_path(self):
        with a.verified_child_context(self.receipt,self.row):
            with self.assertRaises(ValueError):a.require_verified_source_spec(self.row)
    def test_closed_by_default(self):
        with patch.object(a,'EXECUTION_BLOCKED',True):
            with self.assertRaises(RuntimeError):
                with a.verified_child_context(self.receipt,self.row):pass
        with patch.object(a,'MASTER_RECEIPT_SHA256',None):
            with self.assertRaises(RuntimeError):a.verify(self.receipt,self.row)
    def test_direct_indirect_cycles(self):
        graph={'nodes':['bootstrap','launcher','authority','core','row_specs','contracts'],'edges':[['bootstrap','launcher'],['launcher','authority'],['authority','core'],['authority','row_specs'],['authority','contracts']]}
        g.validate(graph)
        for edge in (['core','authority'],['contracts','bootstrap']):
            bad={'nodes':graph['nodes'],'edges':graph['edges']+[edge]}
            with self.assertRaisesRegex(ValueError,'cycle'):g.validate(bad)
if __name__=='__main__':unittest.main()
