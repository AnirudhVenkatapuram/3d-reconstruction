import copy
import unittest
import identity_lock as m


class IdentityLockTests(unittest.TestCase):
    def setUp(self):self.views=m.read(m.VIEW);self.audit=m.read(m.AUDIT)
    @staticmethod
    def metadata(path):return m.read(path),m.sha(path)
    def run_lock(self):return m.reconcile(self.views,self.audit,self.metadata,provenance_hash=m.sha)
    def test_real_metadata_sixteen_fixed_fitting_ids(self):
        lock=self.run_lock()
        self.assertEqual(len(lock['rows']),16)
        self.assertEqual({x['capture'] for x in lock['rows']},{'t02','t04'})
        self.assertTrue(all(x['seed']==42 and x['checkpoint_step']==1000 for x in lock['rows']))
        self.assertTrue(all(x['actual_trainer_camera_index'] is None for x in lock['rows']))
        self.assertFalse(lock['release_authority'])
    def test_wrong_rank_or_heldout_path_rejected(self):
        self.views['captures']['t02']['views'][0]['rank']=1
        with self.assertRaisesRegex(ValueError,'rank rule'):self.run_lock()
        self.setUp();self.views['captures']['t04']['views'][0]['path']=self.audit['scenes']['t04']['splits']['test'][0]
        with self.assertRaisesRegex(ValueError,'rank rule'):self.run_lock()
    def test_image_hash_and_split_leak_rejected(self):
        self.views['captures']['t02']['views'][0]['recorded_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'digest mismatch'):self.run_lock()
        self.setUp();self.audit['scenes']['t02']['splits']['val'][0]=self.audit['scenes']['t02']['splits']['train'][0]
        with self.assertRaisesRegex(ValueError,'overlap'):self.run_lock()
    def test_seed42_prefix_identity_and_provenance_refuse_tampering(self):
        def fake(path):
            data,digest=self.metadata(path);data=copy.deepcopy(data);data['step']=999
            return data,digest
        with self.assertRaisesRegex(ValueError,'prefix metadata'):
            m.reconcile(self.views,self.audit,fake,provenance_hash=m.sha)
        with self.assertRaisesRegex(ValueError,'provenance changed'):
            m.reconcile(self.views,self.audit,self.metadata,provenance_hash=lambda _: '0'*64)


if __name__=='__main__':unittest.main()
