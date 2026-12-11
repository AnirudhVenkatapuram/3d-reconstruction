"""Single-device validation and RNG observation, no release or CUDA setup."""
import hashlib,pickle,random
import numpy as np
import torch

class DeviceRefused(RuntimeError):pass

def validate_device(device):
    device=torch.device(device)
    if device.type=='cpu':return device
    if device.type!='cuda' or device.index is None:raise DeviceRefused('explicit CPU or indexed CUDA device required')
    if not torch.cuda.is_initialized() or torch.cuda.device_count()!=1 or device.index!=torch.cuda.current_device():
        raise DeviceRefused('exactly one already-initialized current CUDA device required')
    return device

def rng_snapshot(device):
    device=validate_device(device)
    value=(random.getstate(),np.random.get_state(),torch.get_rng_state().numpy().tobytes(),
           None if device.type=='cpu' else torch.cuda.get_rng_state(device).cpu().numpy().tobytes())
    return hashlib.sha256(pickle.dumps(value,protocol=4)).hexdigest()
