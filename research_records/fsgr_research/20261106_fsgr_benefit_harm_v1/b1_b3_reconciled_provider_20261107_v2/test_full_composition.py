import hashlib,importlib.util,inspect,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import save_file
import provider

OLD=provider.BASE/'b1_b3_driver_candidate_20261107_v1'
sys.path.insert(0,str(OLD))
fixture_spec=importlib.util.spec_from_file_location('_b3_original_fixture',OLD/'test_driver.py');fixture=importlib.util.module_from_spec(fixture_spec);fixture_spec.loader.exec_module(fixture)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Tests(unittest.TestCase):
 def setUp(self):self.old=set(sys.modules)
 def tearDown(self):
  for name in set(sys.modules)-self.old:
   if name.startswith('_b3_reconciled_'):sys.modules.pop(name,None)
 def test_all_routes_and_maps_with_real_fake_weight_attestation(self):
  mods=provider.load_candidate_sources();L=fixture.L
  for arm in ('C00','C10','C01','C11','CS'):
   for condition in ('aligned','shifted'):
    with self.subTest(arm=arm,condition=condition),tempfile.TemporaryDirectory() as td:
     root=Path(td).resolve();model,trainer,catalog,binding,geometry,sources,olddeps=fixture.fixture(root)
     teacher=torch.nn.Linear(3,3).eval().requires_grad_(False);weights=root/'teacher/model.safetensors';save_file(teacher.state_dict(),str(weights))
     for name in ('config.json','model.safetensors'):
      p=root/'teacher'/name;catalog['teacher_files'][name]={'file':fixture.stat_signature(p),'sha256_from_audit':sha(p)}
     def load_fake(self):
      if self._vggt is None:self._vggt=teacher
      return self._vggt
     model._maybe_load_vggt=types.MethodType(load_fake,model)
     snapshot=root/'teacher';authority={'status':'APPROVED_RESIDENT_TEACHER','schema':'VGGT_RESIDENT_ATTESTATION_V1','identity':'fake-b3','snapshot':{'config_path':str(snapshot/'config.json'),'config_sha256':sha(snapshot/'config.json'),'weights_path':str(weights),'weights_sha256':sha(weights),'snapshot_policy':'materialized','configured_alias':str(snapshot),'canonical_snapshot':str(snapshot)},'source_sha256':{str(Path(__file__).resolve()):sha(__file__),str(Path(inspect.getsourcefile(torch.nn.Linear)).resolve()):sha(Path(inspect.getsourcefile(torch.nn.Linear)).resolve())}}
     authority_path=root/'authority.json';authority_path.write_text(json.dumps(authority));teacher_spec={'teacher_attestation_identity':'fake-b3','teacher_attestation_authority_path':str(authority_path)}
     deps=provider.make_fixture_deps(mods,default_class=olddeps['default_class'],feature_factory=olddeps['feature_factory'],rng_state=fixture.rng,restore_rng=fixture.restore,state_digest=fixture.digest,after_location=L.AFTER_TRAIN_ITERATION,teacher_spec=teacher_spec)
     task=f'B3_t02_s42_r0_{arm}_{condition}_splatfacto_vggt';restored=fixture.fake_restored(task);events=[];aborts=[];cleanup=[]
     fake_vggt=types.ModuleType('vggt.models.vggt');fake_vggt.VGGT=torch.nn.Linear
     with patch.dict(sys.modules,{'vggt.models.vggt':fake_vggt}),patch.object(mods['teacher_attest'],'AUTHORITY_SHA256',sha(authority_path)),patch.object(mods['teacher_attest'],'verify',wraps=mods['teacher_attest'].verify) as attest:
      with provider.compose_fixture(mods['driver'],trainer,deps=deps,kwargs={'task_id':task,'arm':arm,'condition':condition,'restored':restored,'geometry':geometry,'ordered_stems':['a'],'catalog':catalog,'cache_class':fixture.Cache,'teacher_class':torch.nn.Linear,'teacher_sources':sources,'binding':binding,'sinks':{'abort':aborts.append,'event':events.append,'cleanup':cleanup.append}}):
       for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.BEFORE_TRAIN_ITERATION)
       output=model.get_outputs(fixture.Camera());batch={'image_idx':0,'image':torch.tensor([[[.1,.2,.3],[.4,.5,.6]],[[.7,.8,.9],[.3,.5,.7]]])}
       loss=model.get_loss_dict(output,batch);priority=model.info['saliency_map'].clone();sum(loss.values()).backward()
       for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.AFTER_TRAIN_ITERATION)
       self.assertTrue(torch.equal(model.seen['map'],priority));self.assertEqual(attest.call_count,1);self.assertTrue(any(e['status']=='BEFORE_OPERATION' for e in events))
     self.assertFalse(aborts);self.assertFalse(cleanup)
if __name__=='__main__':unittest.main()
