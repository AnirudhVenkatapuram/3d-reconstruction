import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import canonical_config,config_lock as c
from compare import canonical

def digest(b):return hashlib.sha256(b).hexdigest()
class Tests(unittest.TestCase):
    def test_missing_authority(self):
        with self.assertRaisesRegex(RuntimeError,'no independent authority'):c.verify_live_config(None,{})
    def test_matching_and_mutations(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);out=d/'output';spec={'capture':'t02','seed':42,'arm':'C00','setup_output_dir':str(out),'config_authority_path':str(d/'authority'),'config_contract_path':str(d/'contract')}
            p={'kind':'dataclass','class':'nerfstudio.engine.trainer.TrainerConfig','fields': [['_target',{'kind':'paused'}],['output_dir',{'kind':'path','value':'old'}],['other',{'x':1}]]};a=copy.deepcopy(p);a['fields'][0][1]={'kind':'active'};a['fields'][1][1]={'kind':'path','value':str(out)}
            cfg=SimpleNamespace(output_dir=out);h=digest(canonical(p));j=json.dumps({'event':'FULL_CONFIG','status':'PASS','sha256':h,'canonical':p}).encode()+b'\n';(d/'journal').write_bytes(j)
            rows=[{'task_id':f'{capture}_s{seed}_{arm}','status':'PASS','returncode':0,'config_sha256':h,'journal_sha256':digest(j)} for capture in ('t02','t04') for seed in (42,43) for arm in ('N','Z','C00','C10','C01','C11')]
            receipt={'status':'PASS','job_id':'22617004','rows':rows};b=json.dumps(receipt).encode();(d/'receipt').write_bytes(b);rh=digest(b)
            replacement={'_target':{'before':p['fields'][0][1],'after':a['fields'][0][1]},'output_dir':{'before':p['fields'][1][1],'after':a['fields'][1][1]}}
            contract={'task_id':'t02_s42_C00','receipt_sha256':rh,'receipt_path':str(d/'receipt'),'journal_path':str(d/'journal'),'replacements':replacement};b=json.dumps(contract).encode();(d/'contract').write_bytes(b)
            authority={'status':'CONFIG_COMPARISON_AUTHORIZED','rows':{'t02_s42_C00':{'contract_sha256':digest(b),'active_config_sha256':digest(canonical(a))}}};b=json.dumps(authority).encode();(d/'authority').write_bytes(b)
            with patch.object(c,'AUTHORITY_SHA256',digest(b)),patch.object(c,'PAUSED_RECEIPT_SHA256',rh),patch.object(canonical_config,'canonical',return_value=a) as serial:
                self.assertEqual(c.verify_live_config(cfg,spec)['status'],'MATCH_NOT_RELEASE')
                bad=copy.deepcopy(a);bad['fields'][2][1]['x']=2;serial.return_value=bad
                with self.assertRaises(ValueError):c.verify_live_config(cfg,spec)
                serial.return_value=a;cfg.output_dir=d/'wrong'
                with self.assertRaises(ValueError):c.verify_live_config(cfg,spec)
                cfg.output_dir=out;serial.side_effect=ValueError('source hash mismatch')
                with self.assertRaisesRegex(ValueError,'source hash'):c.verify_live_config(cfg,spec)
if __name__=='__main__':unittest.main()
