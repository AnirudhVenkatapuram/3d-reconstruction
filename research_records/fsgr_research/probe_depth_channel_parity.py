"""Read-only RGB/RGB+ED gradient parity and repeated-backward noise probe."""
from pathlib import Path
import copy,hashlib,json,sys
import torch
from nerfstudio.utils.eval_utils import eval_setup

def digest(model):
 return {k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in model.gauss_params.items()}

run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text());out=run/'probe';out.mkdir()
def configure(c):c.load_step=29999;return c
_,pipeline,checkpoint,step=eval_setup(Path(spec['config']),test_mode='val',update_config_callback=configure)
assert step==29999
model=pipeline.model;model.train();model.step=29999;model.optimizers={}
assert model.config.camera_optimizer.mode=='off' and not model.config.use_bilateral_grid
before=digest(model);rows=[];torch.set_num_threads(4)
for i,(camera,batch) in enumerate(pipeline.datamanager.fixed_indices_eval_dataloader):
 gradients={};records={};rgbs={}
 for label,enabled in [('rgb_a',False),('rgb_b',False),('rgb_ed',True)]:
  torch.manual_seed(2026);torch.cuda.manual_seed_all(2026);model.zero_grad(set_to_none=True)
  model.config.output_depth_during_training=enabled
  outputs=model.get_outputs(copy.deepcopy(camera).to(pipeline.device))
  loss=sum(model.get_loss_dict(outputs,batch).values());loss.backward()
  gradients[label]={k:v.grad.detach().cpu().clone() for k,v in model.gauss_params.items()}
  gradients[label]['native_projected_absgrad']=model.info['means2d'].absgrad.detach().cpu().clone()
  rgbs[label]=outputs['rgb'].detach().cpu();records[label]={'photo_loss':float(loss)}
 comparisons={}
 for label in ['rgb_b','rgb_ed']:
  errors={}
  for key,reference in gradients['rgb_a'].items():
   delta=gradients[label][key]-reference
   errors[key]={'relative_l2':float(delta.norm()/reference.norm().clamp_min(1e-20)),
    'max_absolute':float(delta.abs().max())}
  comparisons[label]={'rgb_max_absolute':float((rgbs[label]-rgbs['rgb_a']).abs().max()),'gradient_errors':errors}
 rows.append({'image_index':i,'records':records,'comparisons_to_rgb_a':comparisons})
 print('PARITY_VIEW',i,comparisons,flush=True)
 del gradients,records,rgbs,outputs
 if i==2:break
after=digest(model);assert before==after
result={'checkpoint':str(checkpoint),'step':step,'optimizer_updates':0,'parameters_unchanged':True,
 'parameter_sha256':before,'reporting_test_scored':False,'validation_images_only':True,'per_image':rows,
 'interpretation':'Repeated RGB backward is a local numerical-noise control. Single-step parity does not establish deterministic 30k training or causally explain scene-quality differences.'}
(out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
