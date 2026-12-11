"""Audit one B2 config without creating a real Trainer or model."""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def load_pinned(path,digest,name):
    path=Path(path)
    if sha(path)!=digest:raise RuntimeError(f'{name}: source digest mismatch')
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def construct_without_real_setup(prepare,trainer_cls,capture,seed,arm):
    """Permit only the source's overridden paused-class setup(None) self-test."""
    def prohibited(*args,**kwargs):raise RuntimeError('REAL_TRAINER_INIT_OR_SETUP_FORBIDDEN')
    with patch.object(trainer_cls,'__init__',prohibited),patch.object(trainer_cls,'setup',prohibited):
        return prepare(capture,seed,arm)


def emit(stream,event):
    stream.write(json.dumps(event,sort_keys=True,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())


def serialize_partial(config,serializer,emit_event):
    if not dataclasses.is_dataclass(config):raise RuntimeError('TrainerConfig is not a dataclass')
    partial=[]
    for field in dataclasses.fields(config):
        try:
            value=serializer.canonical(getattr(config,field.name))
            event={'event':'CONFIG_FIELD','name':field.name,'status':'PASS','value':value}
        except Exception as exc:
            event={'event':'CONFIG_FIELD','name':field.name,'status':'ERROR',
                   'error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()}
        emit_event(event);partial.append(event)
    return partial


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--out',required=True)
    p.add_argument('--capture',choices=('t02','t04'),required=True);p.add_argument('--seed',type=int,choices=(42,43),required=True)
    p.add_argument('--arm',choices=('N','Z','C00','C10','C01','C11'),required=True);a=p.parse_args()
    # Exclusive per-row journal survives later exceptions and partial execution.
    with Path(a.out).open('x') as journal:
        emit(journal,{'event':'START','capture':a.capture,'seed':a.seed,'arm':a.arm})
        try:
            if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('SLURM_JOB_ID'):
                raise RuntimeError('CPU Slurm allocation with CUDA explicitly hidden required')
            spec=json.loads(Path(a.spec).read_text())
            for name,pin in spec['source_pins'].items():
                if sha(pin['path'])!=pin['sha256']:raise RuntimeError(f'{name}: source pin changed')
            serializer=load_pinned(spec['source_pins']['serializer']['path'],spec['source_pins']['serializer']['sha256'],'b2_serializer_audit')
            constructor=load_pinned(spec['source_pins']['constructor']['path'],spec['source_pins']['constructor']['sha256'],'b2_constructor_audit')
            inspector=load_pinned(spec['source_pins']['inspector']['path'],spec['source_pins']['inspector']['sha256'],'b2_inspector_audit')
            import torch
            if torch.cuda.is_available():raise RuntimeError('CUDA unexpectedly available')
            from nerfstudio.engine.trainer import Trainer
            if sha(sys.modules[Trainer.__module__].__file__)!=spec['trainer_source_sha256']:
                raise RuntimeError('native Trainer source differs')
            emit(journal,{'event':'SOURCES_CHECKED','trainer_setup':False,'trainer_instance':False})
            config,paused,verifier,receipt=construct_without_real_setup(constructor.prepare,Trainer,a.capture,a.seed,a.arm)
            if config._target is not paused or receipt.get('trainer_setup') is not False or receipt.get('restore_run') is not False or receipt.get('scientific_fit') is not False:
                raise RuntimeError('paused source receipt invalid')
            emit(journal,{'event':'CONSTRUCTED','trainer_setup':False,'trainer_instance':False,
                'paused_stub_setup_none_self_test':True,'checkpoint_deserialization':False,'source_receipt':receipt})
            fields,issues=inspector.inspect_config(config,a.capture,a.seed,a.arm,spec['b2_inspection'])
            baseline=json.loads(Path(spec['source_pins']['prior_result']['path']).read_text())
            old=[r for r in baseline['rows'] if (r.get('capture'),r.get('seed'),r.get('arm'))==(a.capture,a.seed,a.arm)]
            if len(old)!=1 or old[0].get('returncode')!=0 or old[0]['result']['fields']!=fields:
                issues.append('selected config fields differ from completed CPU audit')
            emit(journal,{'event':'SELECTED_FIELDS','fields':fields,'issues':issues})
            if issues:raise RuntimeError('selected configuration comparison failed')
            partial=serialize_partial(config,serializer,lambda event:emit(journal,event))
            # Only this whole-object traversal can detect cross-field aliases.
            try:
                full=serializer.canonical(config)
                canonical=json.dumps(full,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
                if any(x['status']!='PASS' for x in partial):raise RuntimeError('partial and full canonicalization disagree')
                emit(journal,{'event':'FULL_CONFIG','status':'PASS','sha256':hashlib.sha256(canonical).hexdigest(),
                              'canonical':full,'scope':'CPU config only; no release'})
            except Exception as exc:
                emit(journal,{'event':'FULL_CONFIG','status':'ERROR','error_type':type(exc).__name__,
                              'error':str(exc),'traceback':traceback.format_exc()})
                raise
            emit(journal,{'event':'END','status':'PASS','release_authority':False,
                'trainer_setup':False,'trainer_instance':False,'checkpoint_deserialization':False,'gpu_used':False})
        except Exception as exc:
            emit(journal,{'event':'END','status':'FAIL','error_type':type(exc).__name__,
                          'error':str(exc),'traceback':traceback.format_exc(),'release_authority':False})
            raise SystemExit(1)


if __name__=='__main__':main()
