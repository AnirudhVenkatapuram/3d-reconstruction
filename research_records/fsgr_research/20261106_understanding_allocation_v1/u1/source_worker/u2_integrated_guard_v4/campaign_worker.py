"""U2 campaign build candidate; no jobs, trainer setup, or training permitted."""
from pathlib import Path
import json
from pinned_driver import build_pinned_driver,validate_source_plan,sha
from worker_skeleton import NotReleased

ARMS=('N','Z','S','F','R','A','T','FA')
BASE=Path('/scratch/qzf7nj/wriva/fsgr_research')
OUTPUT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u2')
PLAN_SHA={'t02':'73134e36e68a0a82842002f2a5e444b760c88a96a2110fc81976880f0bedef5b','t04':'5243481ae7a46a61895e102da64f4483f8e8a5411092d5fdcae654a60da17b37'}
PREFIX_SHA={('t02',42):'1b3fd659e0b3640442038cedf0db2359587cc9999f4262bc6b5105987af65b68',('t02',43):'32d3f141a0cdfcfb95b4bbe08d21f632c29b15493fbc57ad38e23f5f20cc3041',('t04',42):'b1c19e3d46c640e3ac57b97c5d24174eaf2793dac0e5193165e8f07a3bc64159',('t04',43):'28289ac48e714811f2129a146ce264ee3a5e782ac00459ca2f8d2406c3a48940'}

def task_row(capture,seed,repeat,arm):
    if capture not in PLAN_SHA or type(seed) is not int or seed not in (42,43) or type(repeat) is not int or repeat not in (0,1) or arm not in ARMS:
        raise ValueError('invalid U2 task identity')
    tag=f'U2-{capture}-{seed}-{repeat}-{arm}'
    stage=BASE/f'20261101_{capture}_paired_growth_attribution_v1'
    return dict(task_id=tag,capture=capture,seed=seed,repeat=repeat,arm=arm,
        source_plan=str(stage/'PLAN.json'),source_plan_sha256=PLAN_SHA[capture],
        prefixdir=str(stage/'prefixes'/f'seed{seed}'),prefix_metadata_sha256=PREFIX_SHA[(capture,seed)],
        output_dir=str(OUTPUT/'unreleased_candidate'/tag))

def all_rows():
    return [task_row(c,s,r,a) for c in ('t02','t04') for s in (42,43) for r in (0,1) for a in ARMS]

def apply_paired_settings(config,*,pack,seed,checkpoint,output_dir):
    """Source-derived fixed native settings, no setup or execution."""
    model=config.pipeline.model;dm=config.pipeline.datamanager;parser=dm.dataparser
    config.machine.seed=seed; config.output_dir=Path(output_dir)/'training'
    config.experiment_name=f'paper1_v2_wriva_heldout_s{seed}';config.timestamp='fixed'
    config.vis='tensorboard';config.viewer.quit_on_train_completion=True;config.steps_per_save=1000
    config.steps_per_eval_batch=config.steps_per_eval_image=config.steps_per_eval_all_images=1000000000
    model.camera_optimizer.mode='off';model.background_color='black'
    parser.data=Path(pack);parser.downscale_factor=1;parser.load_3D_points=False
    parser.orientation_method='none';parser.center_method='none';parser.auto_scale_poses=False;parser.scale_factor=1.;parser.scene_scale=1.
    dm.camera_res_scale_factor=1.;dm.cache_images='cpu';dm.cache_images_type='float32';dm.train_cameras_sampling_seed=seed
    settings=dict(random_init=True,num_random=50000,random_scale=3.,cull_alpha_thresh=.1,cull_scale_thresh=.5,
       densify_grad_thresh=.0008,densify_size_thresh=.01,warmup_length=500,refine_every=100,reset_alpha_every=30,
       stop_split_at=15000,stop_screen_size_at=4000,num_downscales=2,resolution_schedule=3000,use_absgrad=True,
       cull_screen_size=.15,split_screen_size=.05,n_split_samples=2)
    for key,value in settings.items():setattr(model,key,value)
    config.load_checkpoint=Path(checkpoint);config.load_dir=None;config.load_scheduler=True
    # Trainer range starts at 1001 after restore; 28999 iterations end at 29999.
    config.max_num_iterations=29999-1000
    return config

def build(row):
    if not isinstance(row,dict):raise ValueError('missing task')
    expected=task_row(row.get('capture'),row.get('seed'),row.get('repeat'),row.get('arm'))
    if row!=expected:raise RuntimeError('task row differs from fixed source identities')
    plan_path=Path(row['source_plan']);validate_source_plan(plan_path,row['source_plan_sha256'])
    plan=json.loads(plan_path.read_text());pack=plan['pack']
    attention_plan=BASE/f"20261028_{row['capture']}_heldout_attention_cache_v1"/'PLAN.json'
    attention=json.loads(attention_plan.read_text())
    if (Path(pack).resolve()!=Path(attention['pack']).resolve() or
        sha(Path(pack)/'transforms.json')!=attention['transforms_sha256'] or
        plan['training_stems']!=attention['training_stems']):
        raise RuntimeError('historical pack or fitting stems differ from attention sources')
    prefix=Path(row['prefixdir']);metadata=json.loads((prefix/'paired_prefix.json').read_text())
    init_path=Path(plan['initializations'][str(row['seed'])]);init_hash=plan['input_sha256'].get(str(init_path))
    if not init_hash or sha(init_path)!=init_hash:raise RuntimeError('native initialization reference identity mismatch')
    args={key:row[key] for key in ('capture','arm','prefixdir','prefix_metadata_sha256','source_plan','source_plan_sha256')}
    config,trainer,info=build_pinned_driver(args)
    apply_paired_settings(config,pack=pack,seed=row['seed'],checkpoint=metadata['checkpoint'],output_dir=row['output_dir'])
    if row['arm'] in ('S','F','R','FA'):bind_feature_guard_after_setup(trainer,arm=row['arm'],capture=row['capture'])
    return config,trainer,dict(info,task_id=row['task_id'],seed=row['seed'],repeat=row['repeat'],output_dir=row['output_dir'],initialization_reference=str(init_path),initialization_sha256=init_hash,first_step=1001,last_step=29999,execution='HARD_BLOCKED')

def launch(*args,**kwargs):raise NotReleased('U2 campaign execution is not released')


def initialization_guard(build_receipt,native_class,on_receipt):
    """Scoped original RNG semantics; caller must keep launch hard-stopped."""
    from pinned_initialization import pinned_native_initialization
    if build_receipt.get('execution')!='HARD_BLOCKED' or build_receipt.get('seed') not in (42,43):
        raise RuntimeError('unverified paused task receipt')
    return pinned_native_initialization(native_class,seed=build_receipt['seed'],
        expected_path=build_receipt['initialization_reference'],expected_sha256=build_receipt['initialization_sha256'],
        on_receipt=on_receipt)


def bind_feature_guard_after_setup(trainer_class,*,arm,capture,source_loader=None,guard_installer=None,fa_adapter_installer=None):
    """Wrap the paused arm's setup; installs train-view/live-teacher checks."""
    if arm not in ('S','F','R','FA'):raise ValueError('feature arm required')
    original_setup=trainer_class.setup
    def setup(self,*args,**kwargs):
        original_setup(self,*args,**kwargs)
        if source_loader is None:
            from audited_sources import load_audited_sources
            sources=load_audited_sources(capture)
        else:sources=source_loader(capture)
        if guard_installer is None:
            from teacher_data_guard import install_teacher_data_guard
            from fsgr.research.paired_state import rng_state,restore_rng,state_digest
            receipt=install_teacher_data_guard(self,arm,sources,rng_state=rng_state,restore_rng=restore_rng,state_digest=state_digest)
        else:receipt=guard_installer(self,arm,sources)
        self._u2_teacher_guard_receipt=receipt
        # FA must perform F's extra photometric backward for the interaction
        # contrast; retain the full combined-loss ADC statistic as in F.
        if arm=='FA':
            if fa_adapter_installer is None:
                from adapter import RoutedAdapter
                from nerfstudio.engine.callbacks import TrainingCallbackLocation
                self._u2_fa_route_adapter=RoutedAdapter(self,'F',TrainingCallbackLocation.AFTER_TRAIN_ITERATION).install()
            else:
                self._u2_fa_route_adapter=fa_adapter_installer(self)
    trainer_class.setup=setup
    return trainer_class


def prepare_claimed(row,*,frozen_lock_path,expected_lock_sha256):
    """Build a paused candidate, then claim task directory and READY receipt.

    Caller must run hashing/bookkeeping via CPU Slurm; this does not submit work.
    It remains impossible to launch or perform a training iteration here.
    """
    from campaign_lock import claim_planned_output
    from task_receipts import append_event
    config,trainer,info=build(row)
    path=claim_planned_output(row,frozen_lock_path,expected_lock_sha256)
    owner_sha=sha(path/'OWNER.json')
    append_event(path,row['task_id'],'READY',expected_owner_sha256=owner_sha)
    return config,trainer,dict(info,owner_path=str(path/'OWNER.json'),owner_sha256=owner_sha,task_state='READY_NOT_RELEASED')
