"""Unreleased two-capture training-only calibration provider candidate."""
from pathlib import Path
import calibration_candidate as calibration
import calibration_scope

PROVIDER_READY=False

def _verify_prefix(bundle,spec):
    trainer=bundle['trainer']
    if type(trainer) is not bundle['expected_trainer_class'] or type(trainer.pipeline.model) is not bundle['expected_model_class']:
        raise RuntimeError('trainer/model identity mismatch')
    restored=bundle['prefix_verifier'](trainer)
    for key in ('checkpoint_sha256','sidecar_sha256'):
        if restored.get(key)!=spec[key]:raise RuntimeError('prefix bytes differ: '+key)
    for key in ('component_digests_verified','first_rgb_verified','first_photo_loss_verified'):
        if restored.get(key) is not True:raise RuntimeError('prefix verification missing: '+key)
    if trainer._start_step != 1001:raise RuntimeError('prefix next step differs')
    return restored

def _select_train_view(trainer,locked_scene,relative_path, *, expected_datamanager_class):
    """Match FullImageDatamanager.next_train copy/camera mechanics without queue mutation."""
    dm=trainer.pipeline.datamanager
    if type(dm) is not expected_datamanager_class:raise RuntimeError('datamanager class mismatch')
    filenames=list(dm.train_dataset.image_filenames)
    stem=Path(relative_path).stem
    indices=[i for i,name in enumerate(filenames) if Path(name).stem==stem]
    if len(indices)!=1 or relative_path not in locked_scene['views']:raise RuntimeError('selected train view identity mismatch')
    idx=indices[0]
    # This is train-only cached data; no evaluation dataset or random queue access.
    batch=dm.cached_train[idx].copy()
    batch['image']=batch['image'].to(dm.device)
    camera=dm.train_cameras[idx:idx+1].to(dm.device)
    if camera.metadata is None:camera.metadata={}
    camera.metadata['cam_idx']=idx
    calibration.verify_view_identity(camera,batch,filenames,locked_scene,relative_path)
    return camera,batch,filenames

def _collect_core(spec,scenes, *, build_capture, scope_factory, lpips, state_digest, select_view, measure_view, finalize):
    """Injected components support fake tests only; caller must pin all real sources."""
    if set(scenes)!={'t02','t04'} or list(spec['capture_order'])!=['t02','t04']:
        raise RuntimeError('fixed capture order required')
    rows=[]
    for capture in ('t02','t04'):
        scene=scenes[capture]
        if len(scene['views'])!=8:raise RuntimeError('exactly eight locked training views per capture required')
        capture_spec=spec['captures'][capture]
        if capture_spec['capture']!=capture or capture_spec['seed']!=42 or capture_spec['step']!=1000:
            raise RuntimeError('incorrect seed or prefix step')
        bundle=build_capture(capture,capture_spec)
        trainer=bundle['trainer']
        try:
            restored=_verify_prefix(bundle,capture_spec)
            with scope_factory(capture,trainer,bundle,restored):
                for relative in scene['views']:
                    camera,batch,names=select_view(trainer,scene,relative,bundle=bundle)
                    # Guarded teacher is initialized only after view identity.
                    result=measure_view(trainer,camera,batch,names,scene,relative,lpips,state_digest(capture,trainer))
                    rows.append({'capture':capture,'path':relative,'seed':42,'checkpoint_step':1000,**result})
        finally:
            dispose=bundle.get('dispose')
            if callable(dispose):dispose()
    if len(rows)!=16:raise RuntimeError('incomplete calibration')
    return finalize(rows)

def collect(*args,**kwargs):
    if not PROVIDER_READY:raise RuntimeError('NOT RELEASED: calibration provider needs real source/view/state/metric integration')
    raise RuntimeError('NOT RELEASED: no approved executable calibration entry')


def _real_capture(capture,spec):
    """Prospective co-located pinned C11 provider; still unconditionally blocked."""
    if capture!=spec.get('capture') or spec.get('seed')!=42 or spec.get('arm')!='C11':
        raise RuntimeError('calibration requires the seed-42 feature-capable common prefix')
    import provider_c as provider
    import release_gate
    path=str(Path(provider.__file__).resolve())
    expected=(Path(__file__).resolve().parent/'provider_c.py').resolve()
    if Path(path)!=expected or spec.get('source_and_input_sha256',{}).get(path)!=release_gate.sha256(path):
        raise RuntimeError('calibration provider source not pinned')
    # provider.build internally retains readiness and independent B1/release gates.
    return provider.build(spec)


def _real_scope(capture,trainer,bundle,restored,*,spec,abort_sink,event_sink):
    if capture!=spec.get('capture'):raise RuntimeError('capture/scope mismatch')
    if any(restored.get(k) is not True for k in ('component_digests_verified','first_rgb_verified','first_photo_loss_verified')):
        raise RuntimeError('restored state not verified')
    return calibration_scope._training_scope(trainer,bundle['input_catalog'],spec,
        abort_sink=abort_sink,event_sink=event_sink,expected_cache_class=bundle['expected_cache_class'],
        expected_teacher_class=bundle['expected_teacher_class'])
