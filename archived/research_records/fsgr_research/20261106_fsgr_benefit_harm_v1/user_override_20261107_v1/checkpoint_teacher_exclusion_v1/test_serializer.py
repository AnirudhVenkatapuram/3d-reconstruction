import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from serializer import payload,save_exclusive
class Pipe(torch.nn.Module):
 def __init__(self):
  super().__init__();self._model=torch.nn.Module();self._model.gauss_params=torch.nn.ParameterDict({'means':torch.nn.Parameter(torch.tensor([1.,2.]))});self._model._vggt=torch.nn.Linear(2,2)
class State:
 def state_dict(self):return {'state':1}
class Checkpoint(unittest.TestCase):
 def test_excludes_teacher_preserves_non_teacher_and_step(self):
  pipe=Pipe(); t=SimpleNamespace(pipeline=pipe,optimizers=SimpleNamespace(optimizers={'g':State()},schedulers={'g':State()}),grad_scaler=State())
  before={k:v.clone() for k,v in pipe.state_dict().items()}; data,excluded=payload(t,29999,teacher_required=True)
  self.assertEqual(data['step'],29999);self.assertTrue(excluded);self.assertTrue(all('_vggt.' not in k for k in data['pipeline']));self.assertTrue(torch.equal(data['pipeline']['_model.gauss_params.means'],before['_model.gauss_params.means']))
  self.assertEqual(set(pipe.state_dict()),set(before));self.assertEqual(data['optimizers']['g'],{'state':1});self.assertEqual(data['schedulers']['g'],{'state':1});self.assertEqual(data['scalers'],{'state':1})
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'checkpoint.ckpt'; receipt=save_exclusive(t,29999,path,teacher_required=True);loaded=torch.load(path,map_location='cpu',weights_only=False)
   self.assertEqual(receipt['excluded_teacher_tensors'],2);self.assertEqual(set(loaded['pipeline']),{'_model.gauss_params.means'});self.assertTrue(torch.equal(loaded['pipeline']['_model.gauss_params.means'],before['_model.gauss_params.means']))
   with self.assertRaises(FileExistsError):save_exclusive(t,29999,path,teacher_required=True)
 def test_rejects_missing_or_unexpected_teacher(self):
  t=SimpleNamespace(pipeline=Pipe(),optimizers=SimpleNamespace(optimizers={},schedulers={}),grad_scaler=State())
  with self.assertRaises(ValueError):payload(t,1001,teacher_required=False)
  t.pipeline._model._vggt=None
  with self.assertRaises(ValueError):payload(t,1001,teacher_required=True)
if __name__=='__main__':unittest.main(verbosity=2)
