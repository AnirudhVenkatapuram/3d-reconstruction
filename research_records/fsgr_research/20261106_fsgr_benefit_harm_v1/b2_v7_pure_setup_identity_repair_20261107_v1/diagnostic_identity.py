"""Strict prospective full-config serializer; not yet run on real B2 config.

It rejects nonportable callables, opaque objects, sets, nonfinite numbers,
cycles and repeated mutable/container references instead of silently losing
meaning. It has no trainer setup, dataset, model or GPU dependency.
"""
import dataclasses
import enum
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import types

BASE=Path(__file__).resolve().parent.parent
BUILDER=BASE/'b1_b2_prepared_harness_20261107_v1/prepare_b2.py'
BUILDER_SHA='5b28b8c7f73da2ef8419326bfa8338d729f859434230ce9263d36b94edf040c8'
TRAINER_SHA='dea32c3450b8e880a14a4c47f109abb8cd8a14e2e8e9875aca56abb68b0b2a99'
METHODS=('setup','train_iteration','train')


def _file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _code_description(code):
    def const(x):
        if isinstance(x,types.CodeType):return {'code':_code_description(x)}
        if isinstance(x,tuple):return {'tuple':[const(y) for y in x]}
        if isinstance(x,bytes):return {'bytes':x.hex()}
        if x is None or type(x) in (str,int,bool):return x
        if type(x) is float and math.isfinite(x):return {'float':x.hex()}
        raise ValueError(f'unsupported factory code constant: {type(x).__name__}')
    return {'name':code.co_name,'qualname':code.co_qualname,'bytecode':code.co_code.hex(),
            'consts':[const(x) for x in code.co_consts],'names':list(code.co_names),
            'varnames':list(code.co_varnames),'freevars':list(code.co_freevars),
            'cellvars':list(code.co_cellvars),'argcount':code.co_argcount,
            'posonlyargcount':code.co_posonlyargcount,'kwonlyargcount':code.co_kwonlyargcount,
            'flags':code.co_flags,'exceptiontable':code.co_exceptiontable.hex()}


def _codes(code):
    yield code
    for item in code.co_consts:
        if isinstance(item,types.CodeType):yield from _codes(item)


def paused_target_descriptor(target):
    """Allow only the pinned B2 factory's exact local paused Trainer class.

    This is code/source identity evidence, not protection from arbitrary code
    execution inside the same Python process and not an execution permission.
    """
    if not isinstance(target,type) or target.__name__!='B2PausedTrainer' or target.__qualname__!='prepare.<locals>.B2PausedTrainer':
        raise ValueError('unapproved local callable/class')
    if _file_sha(BUILDER)!=BUILDER_SHA:raise ValueError('paused factory source digest differs')
    mod=sys.modules.get(target.__module__)
    if mod is None or not getattr(mod,'__file__',None) or Path(mod.__file__).resolve()!=BUILDER.resolve():
        raise ValueError('paused factory module source differs')
    prepare=getattr(mod,'prepare',None)
    if not isinstance(prepare,types.FunctionType) or prepare.__globals__ is not vars(mod) or prepare.__closure__ is not None:
        raise ValueError('paused factory globals or closure differs')
    compiled=compile(BUILDER.read_bytes(),str(BUILDER),'exec')
    by_name={code.co_qualname:code for code in _codes(compiled)}
    expected_prepare=by_name.get('prepare')
    if expected_prepare is None or _code_description(prepare.__code__)!=_code_description(expected_prepare):
        raise ValueError('paused factory code differs from pinned source')
    from nerfstudio.engine.trainer import Trainer
    if target.__bases__!=(Trainer,) or _file_sha(sys.modules[Trainer.__module__].__file__)!=TRAINER_SHA:
        raise ValueError('paused trainer base or source differs')
    allowed={'__module__','__doc__','__dict__','__weakref__',*METHODS}
    if set(vars(target))-allowed:raise ValueError('unexpected paused trainer class attributes')
    method_sha={}
    for name in METHODS:
        fn=vars(target).get(name);expected=by_name.get(f'prepare.<locals>.B2PausedTrainer.{name}')
        if (not isinstance(fn,types.FunctionType) or fn.__globals__ is not vars(mod) or
            fn.__closure__ is not None or fn.__defaults__ is not None or fn.__kwdefaults__ is not None or
            expected is None or _code_description(fn.__code__)!=_code_description(expected)):
            raise ValueError(f'paused trainer method/closure differs: {name}')
        payload=json.dumps(_code_description(fn.__code__),sort_keys=True,separators=(',',':')).encode()
        method_sha[name]=hashlib.sha256(payload).hexdigest()
    return {'kind':'source_pinned_factory_target','factory':'prepare_b2.prepare',
            'target_local_qualname':'prepare.<locals>.B2PausedTrainer',
            'factory_source_path':str(BUILDER.resolve()),'factory_source_sha256':BUILDER_SHA,
            'trainer_base':'nerfstudio.engine.trainer.Trainer','trainer_base_source_sha256':TRAINER_SHA,
            'python_cache_tag':sys.implementation.cache_tag,'method_code_sha256':method_sha,
            'execution_authority':False}


PROVIDER=BASE/'b2_v7_pure_setup_identity_repair_20261107_v1/provider_c.py'
PROVIDER_SHA='9ed79e4c8f674ba52ab61510790781cc8bc0da0c316aa286631917d0e01a04c3'

def active_target_descriptor(target):
    """Recognize only the exact frozen corrected diagnostic provider target."""
    if not isinstance(target,type) or target.__name__!='B2DiagnosticTrainer' or target.__qualname__!='build_config.<locals>.B2DiagnosticTrainer':raise ValueError('unapproved diagnostic target')
    if _file_sha(PROVIDER)!=PROVIDER_SHA:raise ValueError('provider source hash')
    mod=sys.modules.get(target.__module__)
    if mod is None or not getattr(mod,'__file__',None) or Path(mod.__file__).resolve()!=PROVIDER.resolve():raise ValueError('provider module identity')
    build=getattr(mod,'build_config',None)
    if not isinstance(build,types.FunctionType) or build.__globals__ is not vars(mod) or build.__closure__ is not None or build.__defaults__ is not None or build.__kwdefaults__ is not None:raise ValueError('provider factory identity')
    compiled=compile(PROVIDER.read_bytes(),str(PROVIDER),'exec');by_name={c.co_qualname:c for c in _codes(compiled)}
    if _code_description(build.__code__)!=_code_description(by_name['build_config']):raise ValueError('provider factory code')
    from nerfstudio.engine.trainer import Trainer
    trainer_mod=sys.modules.get(Trainer.__module__)
    if target.__bases__!=(Trainer,) or trainer_mod is None or _file_sha(trainer_mod.__file__)!=TRAINER_SHA:raise ValueError('trainer base/source')
    methods=('train','train_iteration')
    if set(vars(target))!={'__module__','__doc__',*methods}:raise ValueError('diagnostic class attributes')
    method_sha={}
    for name in methods:
        fn=vars(target).get(name);expected=by_name.get(f'build_config.<locals>.B2DiagnosticTrainer.{name}')
        if not isinstance(fn,types.FunctionType) or fn.__globals__ is not vars(mod) or fn.__closure__ is not None or fn.__defaults__ is not None or fn.__kwdefaults__ is not None or expected is None or _code_description(fn.__code__)!=_code_description(expected):raise ValueError('diagnostic method/closure '+name)
        method_sha[name]=hashlib.sha256(json.dumps(_code_description(fn.__code__),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'kind':'source_pinned_factory_target','factory':'provider.build_config','target_local_qualname':'build_config.<locals>.B2DiagnosticTrainer','factory_source_path':str(PROVIDER.resolve()),'factory_source_sha256':PROVIDER_SHA,'trainer_base':'nerfstudio.engine.trainer.Trainer','trainer_base_source_sha256':TRAINER_SHA,'python_cache_tag':sys.implementation.cache_tag,'method_code_sha256':method_sha,'execution_authority':False}

NZ_PROVIDER=BASE/'b2_v7_pure_setup_identity_repair_20261107_v1/provider_nz.py'
NZ_PROVIDER_SHA='5196184eb1cfd8c86c14c2a4d5329af2c27cd8d085440acc92519b43f51a9c59'

def nz_target_descriptor(target):
    """Recognize only the exact frozen corrected diagnostic provider target."""
    if not isinstance(target,type) or target.__name__!='NZDiagnosticTrainer' or target.__qualname__!='build_config.<locals>.NZDiagnosticTrainer':raise ValueError('unapproved diagnostic target')
    if _file_sha(NZ_PROVIDER)!=NZ_PROVIDER_SHA:raise ValueError('provider source hash')
    mod=sys.modules.get(target.__module__)
    if mod is None or not getattr(mod,'__file__',None) or Path(mod.__file__).resolve()!=NZ_PROVIDER.resolve():raise ValueError('provider module identity')
    build=getattr(mod,'build_config',None)
    if not isinstance(build,types.FunctionType) or build.__globals__ is not vars(mod) or build.__closure__ is not None or build.__defaults__ is not None or build.__kwdefaults__ is not None:raise ValueError('provider factory identity')
    compiled=compile(NZ_PROVIDER.read_bytes(),str(NZ_PROVIDER),'exec');by_name={c.co_qualname:c for c in _codes(compiled)}
    if _code_description(build.__code__)!=_code_description(by_name['build_config']):raise ValueError('provider factory code')
    from nerfstudio.engine.trainer import Trainer
    trainer_mod=sys.modules.get(Trainer.__module__)
    if target.__bases__!=(Trainer,) or trainer_mod is None or _file_sha(trainer_mod.__file__)!=TRAINER_SHA:raise ValueError('trainer base/source')
    methods=('train','train_iteration')
    if set(vars(target))!={'__module__','__doc__',*methods}:raise ValueError('diagnostic class attributes')
    method_sha={}
    for name in methods:
        fn=vars(target).get(name);expected=by_name.get(f'build_config.<locals>.NZDiagnosticTrainer.{name}')
        if not isinstance(fn,types.FunctionType) or fn.__globals__ is not vars(mod) or fn.__closure__ is not None or fn.__defaults__ is not None or fn.__kwdefaults__ is not None or expected is None or _code_description(fn.__code__)!=_code_description(expected):raise ValueError('diagnostic method/closure '+name)
        method_sha[name]=hashlib.sha256(json.dumps(_code_description(fn.__code__),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'kind':'source_pinned_factory_target','factory':'provider_nz.build_config','target_local_qualname':'build_config.<locals>.NZDiagnosticTrainer','factory_source_path':str(NZ_PROVIDER.resolve()),'factory_source_sha256':NZ_PROVIDER_SHA,'trainer_base':'nerfstudio.engine.trainer.Trainer','trainer_base_source_sha256':TRAINER_SHA,'python_cache_tag':sys.implementation.cache_tag,'method_code_sha256':method_sha,'execution_authority':False}

def _name(value):
    module=getattr(value,'__module__',None);qual=getattr(value,'__qualname__',None)
    if not isinstance(module,str) or not isinstance(qual,str) or module=='__main__' or '<locals>' in qual or '<lambda>' in qual:
        raise ValueError('nonportable callable/class identity')
    obj=importlib.import_module(module)
    for part in qual.split('.'):
        if not hasattr(obj,part):raise ValueError('callable identity is not importable')
        obj=getattr(obj,part)
    if obj is not value:raise ValueError('callable identity resolves to a different object')
    return module+'.'+qual


def canonical(value):
    seen=set()
    def encode(x):
        if x is None or type(x) in (str,bool,int):return x
        if isinstance(x,enum.Enum):
            return {'kind':'enum','class':_name(type(x)),'name':x.name}
        if type(x) is float:
            if not math.isfinite(x):raise ValueError('nonfinite configuration value')
            return {'kind':'float','hex':x.hex()}
        if isinstance(x,Path):return {'kind':'path','value':str(x)}
        if isinstance(x,type) or callable(x):
            if '<locals>' in str(getattr(x,'__qualname__','')):
                if x.__qualname__=='build_config.<locals>.B2DiagnosticTrainer':return active_target_descriptor(x)
                if x.__qualname__=='build_config.<locals>.NZDiagnosticTrainer':return nz_target_descriptor(x)
                return paused_target_descriptor(x)
            return {'kind':'callable','name':_name(x)}
        if dataclasses.is_dataclass(x) and not isinstance(x,type):
            if id(x) in seen:raise ValueError('cycle or shared mutable configuration object')
            seen.add(id(x));defs=dataclasses.fields(x);names={f.name for f in defs}
            extras=set(vars(x))-names if hasattr(x,'__dict__') else set()
            if extras:raise ValueError('unrepresented dynamic dataclass attributes: '+','.join(sorted(extras)))
            return {'kind':'dataclass','class':_name(type(x)),
                    'fields':[[f.name,encode(getattr(x,f.name))] for f in defs]}
        if type(x) in (list,tuple,dict):
            if id(x) in seen:raise ValueError('cycle or shared mutable configuration object')
            seen.add(id(x))
            if type(x) is dict:
                if any(type(k) is not str for k in x):raise ValueError('configuration dictionary keys must be strings')
                return {'kind':'dict','entries':[[k,encode(x[k])] for k in sorted(x)]}
            return {'kind':type(x).__name__,'items':[encode(v) for v in x]}
        raise ValueError(f'unsupported opaque configuration type: {type(x).__module__}.{type(x).__qualname__}')
    return encode(value)


def canonical_bytes(value):
    return json.dumps(canonical(value),ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')


def digest(value):return hashlib.sha256(canonical_bytes(value)).hexdigest()
