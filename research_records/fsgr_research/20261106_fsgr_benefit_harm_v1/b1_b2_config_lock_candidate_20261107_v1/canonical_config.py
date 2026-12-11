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
        if isinstance(x,type) or callable(x):return {'kind':'callable','name':_name(x)}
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
