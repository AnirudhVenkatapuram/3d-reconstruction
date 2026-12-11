"""B3 v7-pure composition candidate; no actual runtime or release."""
import builtins,hashlib,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
SOURCE_SPEC=ROOT/'SOURCE_SPEC.json'
READY=False
ARMS=('C00','C10','C01','C11','CS');CONTEXTS=('aligned','shifted')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(name,entry,overrides=None):
    path=Path(entry['path']).resolve(strict=True);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('source hash '+name)
    module_name='_b3_reconciled_'+name
    if module_name in sys.modules:raise ValueError('private module name already used: '+name)
    spec=importlib.util.spec_from_file_location(module_name,path);mod=importlib.util.module_from_spec(spec)
    override=overrides or {};original=builtins.__import__
    def private_import(module,globals=None,locals=None,fromlist=(),level=0):
        if level==0 and module in override:return override[module]
        return original(module,globals,locals,fromlist,level)
    local=dict(vars(builtins));local['__import__']=private_import;mod.__dict__['__builtins__']=local;sys.modules[module_name]=mod
    try:exec(compile(raw,str(path),'exec'),mod.__dict__)
    except BaseException:del sys.modules[module_name];raise
    if Path(mod.__file__).resolve()!=path or sha(path)!=entry['sha256']:raise ValueError('module origin changed')
    return mod

def load_candidate_sources():
    """Source identity checks only; no authorization or data loading."""
    spec=json.loads(SOURCE_SPEC.read_text())
    if spec.get('status')!='CPU_SOURCE_CANDIDATE_NOT_RELEASE':raise ValueError('invalid source spec')
    entries=spec['sources'];mods={}
    for name in ('provider_c','driver','fit_core','resource','half_shift','map_training','route_contract','catalog','teacher_guard','priority'):
        mods[name]=load(name,entries[name])
    mods['route_adapter']=load('route_adapter',entries['route_adapter'],{'route_contract':mods['route_contract']})
    mods['attestation']=load('attestation',entries['attestation'])
    mods['teacher_attest']=load('teacher_attest',entries['teacher_attest'],{'attestation':mods['attestation']})
    mods['runtime_binding']=load('runtime_binding',entries['runtime_binding'],{'catalog':mods['catalog'],'teacher_attest':mods['teacher_attest']})
    return mods

def prepare_config(base_config,setup_output,*,arm,context,provider):
    """Use audited map-off config and exact v7-pure factory before restore."""
    if arm not in ARMS or context not in CONTEXTS:raise ValueError('unsupported B3 condition')
    output=Path(setup_output)
    if not output.is_absolute() or '..' in output.parts:raise ValueError('fixed absolute setup output required')
    model=base_config.pipeline.model
    if getattr(model,'densify_saliency_lambda',None)!=0 or getattr(model,'max_gaussians',None)!=0:raise ValueError('native map-off zero-cap source required')
    config=provider.build_config(base_config,output)
    if config.output_dir!=output or config.pipeline.model.densify_saliency_lambda!=0 or config.pipeline.model.max_gaussians!=0:raise ValueError('base config changed unexpectedly')
    return config,{'base_arm':'C11' if arm=='CS' else arm,'b3_arm':arm,'context':context,'source_map_lambda':0,'after_restore_map_lambda':.25,'execution_authority':False}

def make_fixture_deps(mods,*,default_class,feature_factory,rng_state,restore_rng,state_digest,after_location,teacher_spec):
    """Bind audited component callables; teacher resident attestation remains separate."""
    def bound(trainer,catalog,*,expected_cache_class,expected_teacher_class):
        return mods['runtime_binding']._bound_training_inputs(trainer,catalog,expected_cache_class=expected_cache_class,expected_teacher_class=expected_teacher_class,teacher_spec=teacher_spec)
    return {'default_class':default_class,'feature_factory':feature_factory,
        'bound_training_inputs':bound,
        'teacher_guard':mods['teacher_guard'].install_teacher_data_guard,
        'rng_state':rng_state,'restore_rng':restore_rng,'state_digest':state_digest,
        'map_training':mods['map_training'].install_map_training,'priority':mods['priority'].attention_error_priority,
        'resource_guard':mods['resource'].guarded_callbacks,'route_adapter':mods['route_adapter'].CandidateRouteAdapter,
        'after':after_location,'map_adc_guard':mods['map_training'].install_map_adc_guard}

def compose_fixture(driver,trainer,*,deps,kwargs):
    """Only invokes the previously CPU-tested fixture scope; no runtime release."""
    return driver._compose_candidate(trainer,deps=deps,**kwargs)

def run_schedule_fixture(fit_core,trainer,native_iteration,before,after,boundary):
    """Reuse exact reconciled native ordering in fabricated tests only."""
    return fit_core.run_schedule(trainer,native_iteration,before,after,boundary)

def open_runtime(*args,**kwargs):
    if not READY:raise RuntimeError('NOT RELEASED: B3 data, runtime and phase gates not integrated')
    raise RuntimeError('NOT RELEASED: create a separately reviewed execution version')
