import hashlib,json,tempfile,types,unittest
from pathlib import Path
import numpy as np
import torch
from unittest.mock import patch
import u3_worker as w
class Tests(unittest.TestCase):
 def test_all_master_rows_have_unique_valid_identities(self):
  rows=[json.loads(x) for x in w.PLAN.read_text().splitlines() if json.loads(x)['phase']=='U3']
  self.assertEqual(len(rows),72)
  self.assertEqual(len({r['task_id'] for r in rows}),72)
  full=[w.replay_identity(r) for r in rows if r['kind']=='full']
  short=[w.fork_identity(r) for r in rows if r['kind']=='short']
  self.assertEqual((len(full),len(short)),(32,40))
  self.assertTrue(all(x['donor_task_id'].startswith('U2-') and '-0-' in x['donor_task_id'] for x in full))
  self.assertTrue(all(x['continuation_steps']==500 for x in short))
 def test_wrong_or_mutated_task_fails(self):
  h=hashlib.sha256(w.PLAN.read_bytes()).hexdigest()
  with self.assertRaises(w.Refused):w.planned_row('U3-unknown',expected_plan_sha=h)
  with self.assertRaises(w.Refused):w.planned_row('U3-unknown',expected_plan_sha='0'*64)
  row=next(json.loads(x) for x in w.PLAN.read_text().splitlines() if 'replay_Z_feature0' in x)
  row['arm']='replay_A_feature0'
  with self.assertRaises(w.Refused):w.replay_identity(row)
 def test_snapshot_and_execution_stop(self):
  w.verify_sources()
  with self.assertRaises(w.Refused):w.execute()
  with self.assertRaises(w.Refused):w.replay_context()
 def test_real_tape_preflight_and_wrong_donor(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);mask=root/'mask.npy';np.save(mask,np.packbits(np.array([0,1,0],dtype=np.uint8)),allow_pickle=False)
   digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
   rng={k:'a'*64 for k in ('python','numpy','torch_cpu','torch_cuda')}
   event=dict(operation='duplicate',before=3,after=4,selected=1,mask_length=3,rng_before=rng,rng_after=rng,mask_file='mask.npy',mask_sha256=digest(mask))
   manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(mode='adaptive_record',exact_event_count_rng_checks=True,total_operations=1,phases=[dict(step=1100,phase='grow',before=3,after=4,operations=[event])])))
   receipt=root/'donor.json';receipt.write_text(json.dumps(dict(task_id='U2-t02-42-0-Z',status='COMPLETE_VALID',tape_manifest_sha256=digest(manifest))))
   kwargs=dict(expected_plan_sha=digest(w.PLAN),donor_tape=root,donor_manifest_sha=digest(manifest),donor_receipt=receipt,donor_receipt_sha=digest(receipt))
   out=w.preflight('U3-t02-42-0-replay_Z_feature0',**kwargs)
   self.assertEqual(out['donor_task_id'],'U2-t02-42-0-Z');self.assertEqual(out['tape_audit']['operations'],1)
   with self.assertRaises(w.Refused):w.preflight('U3-t02-42-0-replay_A_feature0',**kwargs)
   mask.write_bytes(b'tampered')
   with self.assertRaises(RuntimeError):w.preflight('U3-t02-42-0-replay_Z_feature0',**kwargs)
 def test_unreleased_real_replay_scope_is_refused(self):
  with self.assertRaises((w.Refused,FileNotFoundError)):
   w.trainer_replay_scope(None,'U3-t02-42-0-replay_Z_feature0',expected_trust_sha='a'*64,expected_plan_sha='b'*64,donor_tape='x',donor_manifest_sha='c'*64,donor_receipt='d',donor_receipt_sha='e'*64,output_dir='o',abort_sink=lambda _:None)
 def test_replay_scope_uses_f_or_sham_and_never_map(self):
  class FsgrModel:
   def __init__(self):self.training=True;self.strategy=object();self.config=types.SimpleNamespace(densify_saliency_lambda=0)
  class DefaultStrategy:pass
  model=FsgrModel();model.strategy=DefaultStrategy()
  trainer=types.SimpleNamespace(_start_step=1001,pipeline=types.SimpleNamespace(model=model),_u2_restored_receipt={**{k:True for k in ('component_digests_verified','first_rgb_verified','first_photo_loss_verified')},'checkpoint_sha256':'1'*64,'sidecar_sha256':'2'*64},_u2_adapter=types.SimpleNamespace(installed=True,route='S'))
  identity=dict(feature='off',donor_task_id='U2-t02-42-0-Z',internal_task_id='U3a-t02-s42-Z-off-r0')
  calls=[]
  fake=types.SimpleNamespace(replay_scope=lambda *a,**k:calls.append((a,k)) or 'scope')
  with patch.object(w,'_released_contract',return_value={'donor_task_id':identity['donor_task_id'],'master_plan_sha256':'b'*64,'donor_manifest_sha256':'c'*64,'donor_receipt_sha256':'d'*64,'checkpoint_sha256':'1'*64,'sidecar_sha256':'2'*64,'output_dir':'/tmp/u3-nonexistent-test'}),patch.object(w,'preflight',return_value=identity),patch.object(w,'verify_sources',return_value=(None,fake)),patch('gsplat.strategy.default.DefaultStrategy',DefaultStrategy):
   result=w.trainer_replay_scope(trainer,'task',expected_trust_sha='a'*64,expected_plan_sha='b'*64,donor_tape='tape',donor_manifest_sha='c'*64,donor_receipt='r',donor_receipt_sha='d'*64,output_dir='/tmp/u3-nonexistent-test',abort_sink=lambda _:None)
   self.assertEqual(result,'scope');self.assertEqual(calls[0][1]['task_id'],identity['internal_task_id'])
   model.config.densify_saliency_lambda=.25
   with self.assertRaises(w.Refused):w.trainer_replay_scope(trainer,'task',expected_trust_sha='a'*64,expected_plan_sha='b'*64,donor_tape='tape',donor_manifest_sha='c'*64,donor_receipt='r',donor_receipt_sha='d'*64,output_dir='/tmp/u3-nonexistent-test',abort_sink=lambda _:None)
 def test_bounded_actual_callback_sequence_and_finish(self):
  log=[];model=types.SimpleNamespace(step=1000)
  class Pipe:
   def __init__(self):self.model=model
   def train(self):log.append('train')
  class Callback:
   def run_callback_at_location(self,step,location):
    log.append((location,step))
    if location=='before':model.step=step
  class Guard:
   def initial(self):log.append(('guard',model.step))
  class Tape:
   def finish(self):log.append('finish');return {'mode':'replay','exact_event_count_rng_checks':True,'total_operations':0,'phases':[]}
  trainer=types.SimpleNamespace(step=1000,pipeline=Pipe(),callbacks=[Callback()])
  def iteration(t,step):log.append(('iteration',t.step));return torch.tensor(1.),{},{}
  out=w._run_replay_iterations(trainer,{'start_step':1001,'end_step':1002,'max_gpu_seconds':100},Tape(),original_iteration=iteration,before_location='before',after_location='after',guard=Guard(),monotonic=lambda:0.)
  self.assertEqual(out['steps'],2);self.assertEqual(trainer.step,1002);self.assertFalse(out['quality_result'])
  self.assertEqual(log,['train',('before',1001),('guard',1001),('iteration',1001),('after',1001),('guard',1001),'train',('before',1002),('guard',1002),('iteration',1002),('after',1002),('guard',1002),'finish'])
 def test_incomplete_replay_cannot_finish_as_valid(self):
  class Pipe:
   model=types.SimpleNamespace(step=1001)
   def train(self):pass
  class Guard:
   def initial(self):pass
  class Tape:
   def finish(self):raise RuntimeError('Missing replay phases')
  trainer=types.SimpleNamespace(step=1000,pipeline=Pipe(),callbacks=[])
  with self.assertRaisesRegex(RuntimeError,'Missing replay phases'):
   w._run_replay_iterations(trainer,{'start_step':1001,'end_step':1001,'max_gpu_seconds':10},Tape(),original_iteration=lambda t,s:(torch.tensor(1.),{},{}),before_location='before',after_location='after',guard=Guard(),monotonic=lambda:0.)
 def test_fork_schedule_not_silently_substituted(self):
  row=next(json.loads(x) for x in w.PLAN.read_text().splitlines() if 'gradient-3000' in x)
  row['event']=3100
  with self.assertRaises(w.Refused):w.fork_identity(row)
if __name__=='__main__':unittest.main()
