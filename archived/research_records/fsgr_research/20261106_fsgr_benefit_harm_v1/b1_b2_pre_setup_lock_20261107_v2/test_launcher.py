import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import master_launcher as m
import config_lock

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def spec_hash(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')).hexdigest()
class Tests(unittest.TestCase):
    def test_no_anchor(self):
        with self.assertRaisesRegex(RuntimeError,'no launcher trust'):m.verify_inputs('/fake',{})
    def test_no_caller_authority(self):
        with self.assertRaisesRegex(RuntimeError,'no verified master'):m.require_verified_authority({'config_authority_path':'fake'})
        with self.assertRaisesRegex(RuntimeError,'no verified master'):config_lock.verify_live_config(None,{'config_authority_path':'fake'})
    def test_acyclic_authority_and_mismatches(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);files={}
            for n in m.REQUIRED:(p/n).write_text(n);files[n]=sha(p/n)
            spec={'capture':'t02','seed':42,'arm':'C00','config_authority_path':str(p/'authority')}
            authority={'status':'CONFIG_COMPARISON_AUTHORIZED','sources':files,'rows':{'t02_s42_C00':{'spec_sha256':spec_hash(spec)}}};(p/'authority').write_text(json.dumps(authority));anchor=sha(p/'authority')
            # Authority references core sources only; launcher hash is external.
            self.assertNotIn('master_launcher.py',authority['sources'])
            with patch.object(m,'HERE',p),patch.object(m,'TRUSTED_AUTHORITY_SHA256',anchor):
                with m.trusted_session(p/'authority',spec):
                    self.assertEqual(m.require_verified_authority(spec),authority)
                    with self.assertRaises(RuntimeError):m.require_verified_authority(copy.deepcopy(spec))
                    spec['seed']=43
                    with self.assertRaises(ValueError):m.require_verified_authority(spec)
                    spec['seed']=42;(p/'provider.py').write_text('changed')
                    with self.assertRaises(ValueError):m.require_verified_authority(spec)
                with self.assertRaises(RuntimeError):m.require_verified_authority(spec)
    def test_wrong_anchor(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a';p.write_text('{}')
            with patch.object(m,'TRUSTED_AUTHORITY_SHA256','0'*64):
                with self.assertRaises(ValueError):m.verify_inputs(p,{})
    def test_launcher_in_authority_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a';p.write_text(json.dumps({'status':'CONFIG_COMPARISON_AUTHORIZED','sources':{'master_launcher.py':'fake'}}))
            with patch.object(m,'TRUSTED_AUTHORITY_SHA256',sha(p)):
                with self.assertRaisesRegex(ValueError,'source family'):m.verify_inputs(p,{})
if __name__=='__main__':unittest.main()
