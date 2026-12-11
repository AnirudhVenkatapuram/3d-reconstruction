"""B2 calibration candidate: train-only RGB grads; execution hard-blocked.

No GPU, Slurm, dataset or checkpoint is touched on import. Public execution is
unavailable until a separately versioned, master-reviewed integration exists.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import torch

BASE=Path(__file__).resolve().parent.parent
VIEW_PATH=BASE/'b1_master_20261107_v2/LPIPS_CALIBRATION_VIEWS_DRAFT.json'
VIEW_SHA='0fb26e5240575d3f2827d355056d180f16052738fd0cdfdcf009cc7e20fc6ed6'
AUDIT_PATH=BASE/'b1_discovery_data_audit_20261107_v2/RESULT_22611991.json'
AUDIT_SHA='63a8106859352b3b780ad670c7ff61928eae3cb7780c5aebe3609e55053fc54e'
ARITH_PATH=BASE/'b1_master_20261107_v2/lpips_calibration.py'
ARITH_SHA='3166296d621df463735a33869eac538abb942dfae864184d08268331d2346e06'
IMPLEMENTATION_READY=False
EXPECTED_COMPONENTS={
    'fsgr_model':'9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64',
    'fsgr_losses':'f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4',
    'vggt_weights':'f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e',
    'vggt_config':'a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855',
    'lpips_source':'b647ed2ab4d466228931ccd70fa1ef51de61dd9b7cfc308ebdb28e3d4bada88a',
    'lpips_alex_weights':'df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0',
    'alexnet_backbone':'7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02',
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def validated_view_manifest(view_doc,audit_doc):
    if audit_doc.get('status')!='PASS' or set(view_doc.get('captures',{}))!={'t02','t04'}:
        raise ValueError('input audit or capture inventory is invalid')
    result={}
    for cap in ('t02','t04'):
        scene=audit_doc['scenes'][cap]; selected=view_doc['captures'][cap]['views']
        if scene.get('status')!='PASS' or len(selected)!=8:
            raise ValueError(f'{cap}: incomplete training view selection')
        train=scene['splits']['train'];val=scene['splits']['val'];test=scene['splits']['test']
        if len(set(train))!=len(train) or set(train)&(set(val)|set(test)):
            raise ValueError(f'{cap}: train/held-out split overlap')
        records={x['name']:x['sha256'] for x in scene['train_rgb']}
        if len(records)!=len(scene['train_rgb']) or set(records)!=set(train):
            raise ValueError(f'{cap}: training RGB audit coverage incomplete')
        items={}
        for v in selected:
            name=v['path'];expected=v['recorded_sha256']
            if name in items or name not in train or records.get(name)!=expected or not re.fullmatch(r'[0-9a-f]{64}',str(expected)):
                raise ValueError(f'{cap}: selected view missing, repeated, held out or hash-mismatched')
            items[name]=expected
        prefixes=[p for p in scene['prefixes'] if Path(p['path']).parent.name=='seed42']
        if len(prefixes)!=1 or not re.fullmatch(r'[0-9a-f]{64}',str(prefixes[0].get('metadata_sha256',''))):
            raise ValueError(f'{cap}: seed-42 prefix identity missing')
        result[cap]={'views':items,'training_names':list(train),'prefix':prefixes[0]}
    return result


def load_pinned_metadata():
    for path,expected in ((VIEW_PATH,VIEW_SHA),(AUDIT_PATH,AUDIT_SHA),(ARITH_PATH,ARITH_SHA)):
        if sha(path)!=expected:raise RuntimeError(f'candidate input/source identity changed: {path}')
    views=json.loads(VIEW_PATH.read_text());audit=json.loads(AUDIT_PATH.read_text())
    return views,validated_view_manifest(views,audit)


def verify_launch_locks(lock_path,expected_sha):
    """Candidate metadata preflight only; it never unblocks collect().

    All references and source files must be frozen, independently supplied and
    byte-hashed. The caller/master must authenticate the expected lock digest,
    verify Slurm inventory/accounting, and review the provisional schema.
    """
    if not re.fullmatch(r'[0-9a-f]{64}',str(expected_sha)) or sha(lock_path)!=expected_sha:
        raise ValueError('missing or mismatched external launch lock')
    lock=json.loads(Path(lock_path).read_text())
    if lock.get('status')!='FROZEN' or lock.get('phase')!='B2_CORRECTNESS' or lock.get('view_draft_sha256')!=VIEW_SHA or lock.get('discovery_audit_sha256')!=AUDIT_SHA:
        raise ValueError('launch phase, status or source identities differ')
    refs=lock.get('evidence',{})
    required={'master_b1_decision','source_lock','data_lock','prefix_lock','metric_lock','budget_lock'}
    if set(refs)!=required:raise ValueError('required source/data/decision/budget locks missing')
    docs={}
    for name,ref in refs.items():
        if not isinstance(ref,dict) or not re.fullmatch(r'[0-9a-f]{64}',str(ref.get('sha256',''))):
            raise ValueError(f'{name}: missing lock hash')
        p=Path(ref.get('path',''))
        if not p.is_absolute() or not p.is_file() or sha(p)!=ref['sha256']:
            raise ValueError(f'{name}: lock file missing or changed')
        docs[name]=json.loads(p.read_text())
    if docs['master_b1_decision'].get('phase')!='B1' or docs['master_b1_decision'].get('status')!='PASS':
        raise ValueError('B1 master decision is not PASS')
    for name in ('source_lock','data_lock','prefix_lock','metric_lock','budget_lock'):
        if docs[name].get('status')!='FROZEN':raise ValueError(f'{name}: not frozen')
    if docs['data_lock'].get('discovery_audit_sha256')!=AUDIT_SHA or docs['data_lock'].get('view_draft_sha256')!=VIEW_SHA:
        raise ValueError('data lock does not bind fixed views and audited fitting input')
    files=docs['source_lock'].get('files',{})
    if not isinstance(files,dict) or not set(EXPECTED_COMPONENTS)<=set(files):
        raise ValueError('source executable lock lacks required component roles')
    for role,item in files.items():
        path=item.get('path','');expected=item.get('sha256','')
        if not Path(path).is_absolute() or not re.fullmatch(r'[0-9a-f]{64}',str(expected)) or not Path(path).is_file() or sha(path)!=expected:
            raise ValueError('source executable byte lock mismatch')
        if role in EXPECTED_COMPONENTS and expected!=EXPECTED_COMPONENTS[role]:
            raise ValueError(f'{role}: component differs from observed pin')
    if docs['metric_lock'].get('objective')!='LPIPS_ALEX' or docs['metric_lock'].get('normalize') is not True or docs['metric_lock'].get('weights_verified') is not True:
        raise ValueError('LPIPS model or normalization not locked')
    _,scenes=load_pinned_metadata()
    prefixes=docs['prefix_lock'].get('prefixes',{})
    if set(prefixes)!={'t02','t04'}:raise ValueError('both seed-42 prefix locks required')
    for cap in ('t02','t04'):
        p=prefixes[cap];actual=scenes[cap]['prefix']
        if p.get('seed')!=42 or p.get('step')!=1000 or p.get('metadata_sha256')!=actual['metadata_sha256'] or p.get('checkpoint_sha256')!=actual['checkpoint_sha256_recorded'] or p.get('sidecar_sha256')!=actual['sidecar_sha256_recorded']:
            raise ValueError(f'{cap}: prefix lock differs from audited metadata')
        meta_path=Path(actual['path'])
        if not meta_path.is_file() or sha(meta_path)!=p['metadata_sha256']:
            raise ValueError(f'{cap}: prefix metadata bytes changed')
        meta=json.loads(meta_path.read_text());checkpoint=Path(meta['checkpoint']);sidecar=meta_path.parent/'sidecar.pt'
        if (not checkpoint.is_file() or not sidecar.is_file() or sha(checkpoint)!=p['checkpoint_sha256'] or
            sha(sidecar)!=p['sidecar_sha256'] or meta.get('step')!=1000 or meta.get('next_step')!=1001):
            raise ValueError(f'{cap}: checkpoint/sidecar bytes or step differ')
    budget=docs['budget_lock']
    remaining=budget.get('remaining_gpu_hours')
    if (budget.get('phase')!='B2' or budget.get('correctness_cap_gpu_hours')!=4 or
        type(remaining) not in (int,float) or not math.isfinite(remaining) or not 0<remaining<=4 or
        budget.get('global_two_gpu_inventory_verified') is not True):
        raise ValueError('B2 correctness budget or GPU inventory not locked')
    return {'status':'METADATA_CHECK_ONLY_NOT_RELEASE','view_count':16,'release_authority':False}


def verify_view_identity(camera,batch,train_filenames,locked_scene,view_path):
    """Check index/stem/source hash before invoking the feature teacher."""
    if view_path not in locked_scene['views']:
        raise ValueError('view is not one of the 16 fixed fitting images')
    if len(train_filenames)!=len(locked_scene['training_names']):raise ValueError('actual training count differs')
    actual_stems=[Path(x).stem for x in train_filenames]
    locked_stems=[Path(x).stem for x in locked_scene['training_names']]
    if len(set(actual_stems))!=len(actual_stems) or set(actual_stems)!=set(locked_stems):
        raise ValueError('actual fitting camera set differs from locked split')
    if not isinstance(getattr(camera,'metadata',None),dict):raise ValueError('camera metadata missing')
    def index(value):
        if isinstance(value,torch.Tensor):
            if value.numel()!=1:raise ValueError('index must be scalar')
            value=value.item()
        if type(value) is not int:raise ValueError('index must be integer')
        return value
    ci=index(camera.metadata.get('cam_idx'));bi=index(batch.get('image_idx'))
    if ci!=bi or not 0<=ci<len(actual_stems) or actual_stems[ci]!=Path(view_path).stem:
        raise ValueError('camera/batch/view identity mismatch')
    path=Path(train_filenames[ci])
    if not path.is_file() or sha(path)!=locked_scene['views'][view_path]:
        raise ValueError('actual training image bytes differ from locked fitting input')
    return ci


def _frozen_eval(net,name):
    if not isinstance(net,torch.nn.Module) or any(m.training for m in net.modules()):
        raise ValueError(f'{name} must be a frozen eval module')
    if any(p.requires_grad or p.grad is not None for p in net.parameters()):
        raise ValueError(f'{name} parameters must have no gradients')


def measure_rgb_gradients(*,model,outputs,batch,lpips_alex,state_digest):
    """Measure beta*VGGT and unweighted LPIPS norms w.r.t. raw rendered RGB.

    Call only after source, training-image and actual fitted-teacher guards.
    LPIPS must be pinned/frozen and accept BCHW inputs in [0,1] with
    `normalize=True`. This function cannot verify the adapter's checkpoint or
    externally supplied state-digest coverage by itself.
    """
    if not callable(state_digest):raise ValueError('full state digest callback required')
    before=state_digest()
    if not isinstance(before,str) or not re.fullmatch(r'[0-9a-f]{64}',before):raise ValueError('invalid pre-state digest')
    cfg=model.config
    if (not model.training or cfg.enable_perceptual_loss is not True or cfg.beta!=1e-5 or
        cfg.perceptual_target_source!='matched_gt' or cfg.perceptual_every_n_steps!=1):
        raise ValueError('actual matched-GT feature configuration differs')
    _frozen_eval(getattr(model,'_vggt',None),'VGGT')
    _frozen_eval(lpips_alex,'LPIPS')
    rgb=outputs['rgb']
    if not isinstance(rgb,torch.Tensor) or rgb.ndim!=3 or rgb.shape[-1]!=3 or not rgb.requires_grad:
        raise ValueError('render RGB must be differentiable HWC')
    gt=model.composite_with_background(model.get_gt_img(batch['image']),outputs['background']).detach()
    pred=rgb
    if 'mask' in batch:
        mask=model._downscale_if_required(batch['mask']).to(rgb)
        if tuple(mask.shape[:2])!=tuple(rgb.shape[:2]):raise ValueError('fitting mask/render mismatch')
        pred=pred*mask;gt=gt*mask
    if gt.shape!=pred.shape or not torch.isfinite(pred).all() or not torch.isfinite(gt).all():
        raise ValueError('fitting RGB/GT shape or values invalid')
    if float(pred.min())<0 or float(pred.max())>1 or float(gt.min())<0 or float(gt.max())>1:
        raise ValueError('LPIPS inputs must use normalized RGB [0,1]')
    # Reuse the source model's matched-GT loss path, including beta and the
    # installed fitting-only guard. Do not use a route adapter that zeros C00.
    losses=model.get_loss_dict(outputs,batch)
    feature=losses.get('perceptual_vggt')
    if not isinstance(feature,torch.Tensor) or feature.numel()!=1 or not feature.requires_grad or not torch.isfinite(feature).all():
        raise ValueError('actual beta-weighted live feature scalar is invalid')
    lpips=lpips_alex(pred.permute(2,0,1)[None],gt.permute(2,0,1)[None],normalize=True)
    if not isinstance(lpips,torch.Tensor) or lpips.numel()!=1 or not lpips.requires_grad or not torch.isfinite(lpips).all():
        raise ValueError('unweighted LPIPS scalar is invalid')
    vg,=torch.autograd.grad(feature,rgb,retain_graph=True,allow_unused=False)
    lg,=torch.autograd.grad(lpips,rgb,retain_graph=False,allow_unused=False)
    if not torch.isfinite(vg).all() or not torch.isfinite(lg).all():raise ValueError('nonfinite RGB gradient')
    a=float(torch.linalg.vector_norm(vg.detach()));b=float(torch.linalg.vector_norm(lg.detach()))
    if not all(math.isfinite(x) and x>0 for x in (a,b)):raise ValueError('zero or nonfinite RGB gradient norm')
    _frozen_eval(model._vggt,'VGGT');_frozen_eval(lpips_alex,'LPIPS')
    if state_digest()!=before:raise RuntimeError('calibration changed the audited training state')
    return {'beta_vggt_rgb_grad_norm':a,'lpips_rgb_grad_norm':b}


def finalize(view_doc,rows):
    if sha(ARITH_PATH)!=ARITH_SHA:raise RuntimeError('calibration arithmetic source changed')
    spec=importlib.util.spec_from_file_location('pinned_lpips_calibration',ARITH_PATH)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.calibrate(view_doc,rows)


def collect(*args,**kwargs):
    if not IMPLEMENTATION_READY:
        raise RuntimeError('NOT RELEASED: real trainer/view provider, LPIPS weights and full-state audit not integrated')
    raise RuntimeError('NOT RELEASED: execution boundary requires a new reviewed version')
