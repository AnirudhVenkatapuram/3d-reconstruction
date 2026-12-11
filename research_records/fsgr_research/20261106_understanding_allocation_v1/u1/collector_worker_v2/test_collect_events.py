import hashlib,json,types,unittest,sys
from pathlib import Path
import collect_events as c
sys.path.insert(0,str(c.V19))
from test_event_receipts import Tests as EventFixture

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Tests(unittest.TestCase):
 def setUp(self):
  self.fixture=EventFixture();self.fixture.setUp();self.addCleanup(self.fixture.doCleanups);f=self.fixture
  devices={}
  for j in ['101','102']:
   p=f.root/('device-'+j+'.json');p.write_text(json.dumps(dict(slurm_id=j,gpu_type='NVIDIA RTX A6000',account='ml_at_uva')));devices[j]=dict(path=str(p),sha256=sha(p))
  self.contract={k:f.frozen[k] for k in ('spec_sha256','manifest_sha256','source_sha256','input_sha256','jobs')}
  self.contract.update(version=1,phase='U2',mode='correctness',source_pin_sha256=c.V19_PIN,devices=devices,events={'A':{'path':str(f.a),'sha256':f.ash},'T':{'path':str(f.t),'sha256':f.tsh}})
  self.path=f.root/'contract.json';self.output=f.root/'result.json';self.path.write_text(json.dumps(self.contract));self.contract_sha=sha(self.path)
  self.stdout='101|COMPLETED|50|gres/gpu=1|0:0|ml_at_uva|gpu\n102|COMPLETED|60|gres/gpu=1|0:0|ml_at_uva|gpu\n'
 def runit(self,stdout=None):
  def run(cmd,**kw):
   self.assertIn('--format=JobID,State,ElapsedRaw,AllocTRES,ExitCode,Account,Partition',cmd)
   return types.SimpleNamespace(returncode=0,stdout=self.stdout if stdout is None else stdout,stderr='')
  return c.main(self.path,self.contract_sha,self.output,runner=run)
 def test_real_array_accounting_format(self):
  actual='22527416_0|COMPLETED|874|billing=177,cpu=4,gres/gpu=1,mem=32G,node=1|0:0|ml_at_uva|gpu-a6000\n'
  normalized=c.normalize_accounting(actual)
  self.assertEqual(normalized,'22527416_0|COMPLETED|874|billing=177,cpu=4,gres/gpu=1,mem=32G,node=1|0:0\n')
  from phase_contract import parse_sacct
  self.assertEqual(parse_sacct(normalized)['22527416_0']['gpu_count'],1)
 def test_actual_array_id_roundtrip(self):
  f=self.fixture
  jobs=['22527416_0','22527416_1']
  for arm,path,job in [('A',f.a,jobs[0]),('T',f.t,jobs[1])]:
   event=path/'EVENT.json';r=json.loads(event.read_text());r['slurm_id']=job
   event.write_text(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n')
   self.contract['events'][arm]['sha256']=sha(event)
  devices={}
  for job in jobs:
   p=f.root/('device-'+job+'.json');p.write_text(json.dumps(dict(slurm_id=job,gpu_type='NVIDIA RTX A6000',account='ml_at_uva')));devices[job]=dict(path=str(p),sha256=sha(p))
  self.contract['jobs']=jobs;self.contract['devices']=devices;self.path.write_text(json.dumps(self.contract));self.contract_sha=sha(self.path)
  text='22527416_0|COMPLETED|874|billing=177,cpu=4,gres/gpu=1,mem=32G,node=1|0:0|ml_at_uva|gpu-a6000\n22527416_1|COMPLETED|894|billing=177,cpu=4,gres/gpu=1,mem=32G,node=1|0:0|ml_at_uva|gpu-a6000\n'
  self.assertEqual(self.runit(text)['typed_xor']['clone'],2)
 def test_valid_and_exclusive(self):
  r=self.runit();self.assertEqual(r['typed_xor']['clone'],2);self.assertFalse(r['launch_allowed'])
  with self.assertRaises(FileExistsError):self.runit()
 def test_bad_account_and_missing_job(self):
  for text in (self.stdout.replace('ml_at_uva','wrong',1),self.stdout.splitlines()[0]+'\n'):
   with self.assertRaises(Exception):self.runit(text)
  self.assertFalse(self.output.exists())
 def test_bad_device(self):
  Path(self.contract['devices']['101']['path']).write_text('{}')
  with self.assertRaises(c.Refused):self.runit()
 def test_tampered_contract(self):
  self.path.write_text('{}')
  with self.assertRaises(c.Refused):self.runit()
if __name__=='__main__':unittest.main()
