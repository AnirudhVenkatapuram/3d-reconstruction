"""CPU-only constructor check, no Trainer.setup, training, or GPU allowed."""
import os
import torch

def instantiate_cpu_guarded(config,paused_trainer):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or torch.cuda.is_available():raise RuntimeError('CUDA must be hidden for constructor inspection')
    if config._target is not paused_trainer or config.machine.device_type!='cpu':raise RuntimeError('unexpected target or device')
    if not getattr(paused_trainer,'_u2_skeleton_bound',False) or getattr(paused_trainer.train_iteration,'__u2_guard__',None)!='hard-stop-v1':
        raise RuntimeError('unverified hard-stop trainer')
    trainer=config.setup(local_rank=0,world_size=1)
    if type(trainer) is not paused_trainer or trainer.device!='cpu':raise RuntimeError('constructed trainer mismatch')
    return trainer
