"""Native prefix verifier adapted from frozen run_growth_fork_derived.py.

No trainer creation, no GPU job submission, no training entrypoint. All runtime
primitives are injected from the frozen worker and must be audited by caller.
"""
from pathlib import Path
import hashlib,json

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def make_real_prefix_verifier(prefixdir,deps,*,expected_meta_sha256):
    p=Path(prefixdir);meta_path=p/'paired_prefix.json';side_path=p/'sidecar.pt'
    meta_hash=sha(meta_path)
    if not isinstance(expected_meta_sha256,str) or meta_hash!=expected_meta_sha256: raise RuntimeError('prefix metadata is not pinned')
    meta=json.loads(meta_path.read_text())
    if meta.get('step')!=1000 or meta.get('next_step')!=1001: raise RuntimeError('unexpected native prefix step')
    keys={'rgb','camera','stem','losses'}
    if set(meta.get('first_forward',{}))!=keys: raise RuntimeError('missing historical native first-forward dictionary digest')
    for key in ('checkpoint_sha256','sidecar_sha256'):
        if not isinstance(meta.get(key),str) or len(meta[key])!=64:raise RuntimeError('invalid saved hash')
    checkpoint=Path(meta['checkpoint'])
    def check_files():
        if sha(meta_path)!=meta_hash or sha(checkpoint)!=meta['checkpoint_sha256'] or sha(side_path)!=meta['sidecar_sha256']:
            raise RuntimeError('prefix metadata/checkpoint/sidecar changed')
    def verify(trainer):
        check_files();sidecar=deps.load_sidecar(side_path);check_files()
        rebound=deps.rebind(trainer)
        def restore():
            deps.restore_sidecar(trainer,sidecar);deps.restore_rng(sidecar['rng'])
        restore()
        if deps.component_digests(trainer)!=meta['component_digests']: raise RuntimeError('prefix restored-state digest mismatch')
        model=trainer.pipeline.model;dm=trainer.pipeline.datamanager
        names=[Path(x).stem for x in dm.train_dataset.image_filenames]
        original_outputs=model.get_outputs;original_loss=model.get_loss_dict;first={};photo={}
        # Probe native photometry BEFORE any intended feature/map intervention.
        cfg=getattr(model,'config',None); saved={}
        if cfg is not None:
            for name,disabled in (('enable_perceptual_loss',False),('beta',0.),('saliency_weighted_l1',False)):
                if hasattr(cfg,name):saved[name]=getattr(cfg,name);setattr(cfg,name,disabled)
        def outputs(camera):
            value=original_outputs(camera);idx=int(camera.metadata['cam_idx'])
            if not 0<=idx<len(names):raise RuntimeError('invalid train camera index')
            first.update(rgb=deps.state_digest(value['rgb']),camera=deps.state_digest(camera),stem=names[idx]);return value
        def losses(outputs,batch,metrics_dict=None):
            value=original_loss(outputs,batch,metrics_dict)
            if 'main_loss' not in value:raise RuntimeError('native photometric loss missing')
            first['losses']=deps.state_digest(value);photo['main_loss']=deps.state_digest(value['main_loss'])
            return value
        try:
            model.get_outputs=outputs;model.get_loss_dict=losses;trainer.pipeline.train()
            for callback in trainer.callbacks:callback.run_callback_at_location(1001,location=deps.before_location)
            with deps.autocast(trainer):trainer.pipeline.get_train_loss_dict(step=1001)
            if first!=meta['first_forward']:raise RuntimeError('historical native first forward mismatch')
        finally:
            model.get_outputs=original_outputs;model.get_loss_dict=original_loss
            for name,value in saved.items():setattr(cfg,name,value)
            restore()
        if deps.component_digests(trainer)!=meta['component_digests']:raise RuntimeError('first forward changed captured state')
        check_files()
        return dict(checkpoint_sha256=meta['checkpoint_sha256'],sidecar_sha256=meta['sidecar_sha256'],
                    metadata_sha256=meta_hash,component_digests_verified=True,first_rgb_verified=True,
                    first_photo_loss_verified=True,first_photo_loss_basis='same-source whole native loss dictionary digest',
                    photo_loss_sha256_new=photo['main_loss'],historical_loss_dict_sha256=first['losses'],rebound_groups=rebound)
    return verify
