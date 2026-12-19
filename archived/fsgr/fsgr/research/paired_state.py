"""Complete single-device native-training state for paired experimental forks.

Nerfstudio checkpoints do not contain density-control statistics or camera/RNG
queues. This sidecar supplements, rather than replaces, its native checkpoint.
"""
import copy
import dataclasses
import hashlib
import random

import numpy as np
import torch


def state_digest(value):
    digest = hashlib.sha256()
    def add(obj):
        if isinstance(obj, torch.Tensor):
            tensor = obj.detach().cpu().contiguous()
            digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(obj, np.ndarray):
            digest.update(str((obj.dtype.str, obj.shape)).encode()); digest.update(obj.tobytes())
        elif isinstance(obj, dict):
            digest.update(b'dict')
            for key in sorted(obj, key=repr): add(key); add(obj[key])
        elif isinstance(obj, (tuple, list)):
            digest.update(type(obj).__name__.encode())
            for item in obj: add(item)
        elif dataclasses.is_dataclass(obj):
            add({field.name: getattr(obj, field.name) for field in dataclasses.fields(obj)})
        elif obj is None or isinstance(obj, (str, bool, int, float)):
            digest.update(repr(obj).encode())
        else:
            raise TypeError(f'Unsupported state digest type: {type(obj)}')
        digest.update(b'\0')
    add(value)
    return digest.hexdigest()


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu']); torch.cuda.set_rng_state_all(state['torch_cuda'])


def capture_sidecar(trainer):
    dm = trainer.pipeline.datamanager
    model = trainer.pipeline.model
    if not hasattr(dm, 'random_generator'):
        raise RuntimeError('This paired runner requires native random camera sampling')
    return dict(step=trainer.step, model_step=model.step,
                strategy_state=copy.deepcopy(model.strategy_state),
                train_unseen_cameras=list(dm.train_unseen_cameras),
                eval_unseen_cameras=list(dm.eval_unseen_cameras),
                camera_random_state=dm.random_generator.getstate(),
                train_cameras=copy.deepcopy(dm.train_cameras),
                rng=rng_state())


def restore_sidecar(trainer, sidecar):
    """Restore non-checkpoint state; call restore_rng only after all checks."""
    dm = trainer.pipeline.datamanager
    model = trainer.pipeline.model
    model.strategy_state = copy.deepcopy(sidecar['strategy_state'])
    dm.train_unseen_cameras = list(sidecar['train_unseen_cameras'])
    dm.eval_unseen_cameras = list(sidecar['eval_unseen_cameras'])
    dm.random_generator.setstate(sidecar['camera_random_state'])
    dm.train_cameras = copy.deepcopy(sidecar['train_cameras'])
    model.step = sidecar['model_step']; trainer.step = sidecar['step']
    trainer._start_step = sidecar['step'] + 1


def component_digests(trainer, sidecar=None):
    sidecar = capture_sidecar(trainer) if sidecar is None else sidecar
    return dict(pipeline=state_digest(trainer.pipeline.state_dict()),
                optimizers=state_digest({k:v.state_dict() for k,v in trainer.optimizers.optimizers.items()}),
                schedulers=state_digest({k:v.state_dict() for k,v in trainer.optimizers.schedulers.items()}),
                scaler=state_digest(trainer.grad_scaler.state_dict()),
                strategy=state_digest(sidecar['strategy_state']),
                camera_queue=state_digest(sidecar['train_unseen_cameras']),
                camera_sampler=state_digest(sidecar['camera_random_state']),
                train_cameras=state_digest(sidecar['train_cameras']),
                rng=state_digest(sidecar['rng']))
