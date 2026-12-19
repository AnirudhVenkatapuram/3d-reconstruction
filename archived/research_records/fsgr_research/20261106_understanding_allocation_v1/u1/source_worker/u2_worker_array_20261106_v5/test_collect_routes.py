import copy,hashlib,json,tempfile,types,unittest
from pathlib import Path
import collect_routes as c

H=lambda x:x*64
COMP={k:H('a') for k in c.COMPONENTS}
def result(arm,job,source):
 photo=H('b');combined=photo if arm=='S' else H('c')
 feature={'route':'S' if arm=='S' else 'F','raw_sha256':H('d'),'applied_sha256':H('e') if arm=='S' else H('d'),'raw_nonzero':True,'applied_nonzero':arm!='S'}
 d={'before':{'components':dict(COMP)},'after_iteration':{'loss':H('f'),'loss_dict':H('1'),'parameter_gradients':{'means':H('2')},'means2d_absgrad':combined},'after_callbacks':{},'adc_absgrad_sha256':photo if arm in ('R','S') else combined,'photo_adc_sha256':photo,'feature':feature}
 return {'phase':'U2','mode':'correctness','status':'PROBE_OUTPUT_NOT_YET_AUDITED','probe_id':'U2-probe-'+arm,'task_id':'U2-t02-42-0-'+arm,'slurm_id':job,'source_manifest_sha256':source,'spec_sha256':H('3'),'manifest_sha256':H('4'),'input_lock_sha256':H('5'),'first_step_diagnostic':d,'first_step':1001,'last_step':1100,'growth_callback_observed':True}

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.source=digest(Path(c.__file__).parent/'SOURCE_PIN.json');self.runs={};self.bindings={};self.jobs=[]
  for i,arm in enumerate(('F','R','S','FA')):
   job=f'123_{i}';self.jobs.append(job);r=result(arm,job,self.source);self.runs[arm]=r
   rp=self.root/(arm+'-result.json');rp.write_text(json.dumps(r))
   device={'phase':'U2','mode':'correctness','task_id':r['task_id'],'probe_id':r['probe_id'],'slurm_id':job,'gpu_type':'NVIDIA RTX A6000','account':'ml_at_uva','source_manifest_sha256':self.source,'input_lock_sha256':H('5')}
   dp=self.root/(arm+'-device.json');dp.write_text(json.dumps(device))
   self.bindings[arm]={'result_path':str(rp),'result_sha256':digest(rp),'device_path':str(dp),'device_sha256':digest(dp)}
  self.contract={'version':1,'phase':'U2','mode':'correctness','spec_sha256':H('3'),'manifest_sha256':H('4'),'source_sha256':self.source,'input_sha256':H('5'),'jobs':self.jobs,'runs':self.bindings}
  self.cp=self.root/'contract.json';self.cp.write_text(json.dumps(self.contract));self.out=self.root/'out.json'
 def accounting(self,cmd,**kw):
  self.assertIn('--format=JobID,State,ElapsedRaw,AllocTRES,ExitCode,Account,Partition',cmd)
  return types.SimpleNamespace(returncode=0,stdout=''.join(f'{j}|COMPLETED|30|gres/gpu=1|0:0|ml_at_uva|gpu\n' for j in self.jobs),stderr='')
 def test_full_collector_and_exclusive_output(self):
  out=c.main(self.cp,digest(self.cp),self.out,runner=self.accounting)
  self.assertEqual(out['status'],'CONDITIONAL_ROUTE_CHECK_PASS');self.assertFalse(out['launch_allowed']);self.assertEqual(out['allocated_gpu_seconds'],120)
  with self.assertRaises(FileExistsError):c.main(self.cp,digest(self.cp),self.out,runner=self.accounting)
 def test_fails_ineffective_route_gradient_or_sham(self):
  for mutate in ('adc','grad','sham','missing'):
   v=copy.deepcopy(self.runs)
   if mutate=='adc':v['R']['first_step_diagnostic']['adc_absgrad_sha256']=H('c')
   if mutate=='grad':v['R']['first_step_diagnostic']['after_iteration']['parameter_gradients']['means']=H('9')
   if mutate=='sham':v['S']['first_step_diagnostic']['feature']['applied_nonzero']=True
   if mutate=='missing':del v['F']['first_step_diagnostic']['photo_adc_sha256']
   with self.subTest(mutate=mutate),self.assertRaises(c.Refused):c.validate_evidence(v)
 def test_accounting_and_device_failure(self):
  def bad(cmd,**kw):return types.SimpleNamespace(returncode=0,stdout='123_0|COMPLETED|30|gres/gpu=1|0:0|ml_at_uva|gpu\n',stderr='')
  with self.assertRaises(c.Refused):c.main(self.cp,digest(self.cp),self.out,runner=bad)
  p=Path(self.bindings['F']['device_path']);p.write_text('{}')
  with self.assertRaises(c.Refused):c.main(self.cp,digest(self.cp),self.out,runner=self.accounting)
 def test_incomplete_probe_is_rejected(self):
  path=Path(self.bindings['F']['result_path']);r=json.loads(path.read_text());r['growth_callback_observed']=False;path.write_text(json.dumps(r))
  self.bindings['F']['result_sha256']=digest(path);self.cp.write_text(json.dumps(self.contract))
  with self.assertRaises(c.Refused):c.main(self.cp,digest(self.cp),self.out,runner=self.accounting)
 def test_prestate_mismatch_or_fa_path_difference(self):
  for arm,key in [('S','rng'),('FA','pipeline')]:
   v=copy.deepcopy(self.runs);v[arm]['first_step_diagnostic']['before']['components'][key]=H('9')
   with self.assertRaises(c.Refused):c.validate_evidence(v)
  v=copy.deepcopy(self.runs);v['FA']['first_step_diagnostic']['photo_adc_sha256']=H('9')
  with self.assertRaises(c.Refused):c.validate_evidence(v)
