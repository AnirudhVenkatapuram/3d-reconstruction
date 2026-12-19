"""Read-only CPU constructor probe; old U2 config is NOT a B2 task or release.

The preserved U2 builder provides an actual TrainerConfig and paused Trainer
class. This script neither calls Trainer.setup() nor installs B controls. It
tests only whether the legacy constructor can inform a future B2 worker.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
    raise RuntimeError('explicit CUDA_VISIBLE_DEVICES="" is required')
legacy = Path(__file__).resolve().parents[2] / '20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
sys.path.insert(0, str(legacy))

import torch
if torch.cuda.is_available():
    raise RuntimeError('CUDA must be unavailable')
from campaign_worker import task_row
from integrated_driver import prepare

pin = hashlib.sha256((legacy / 'SOURCE_PIN.json').read_bytes()).hexdigest()
candidate = prepare(task_row('t02', 42, 0, 'F'), snapshot_dir=legacy, expected_manifest_sha=pin)
config, trainer = candidate.config, candidate.trainer_class
assert config._target is trainer
assert getattr(trainer.train_iteration, '__u2_guard__', None) == 'hard-stop-v1'
assert candidate.build_receipt['execution'] == 'HARD_BLOCKED'
assert config.pipeline.model.enable_perceptual_loss
print(json.dumps({'result': 'PASS_CONSTRUCTOR_ONLY', 'legacy_u2_not_b2': True,
                  'trainer_setup': False, 'training': False, 'gpu_used': False,
                  'source_manifest_sha256': pin,
                  'trainer_class': trainer.__module__ + '.' + trainer.__name__,
                  'mixed_precision': config.mixed_precision,
                  'use_grad_scaler': config.use_grad_scaler,
                  'target_source': str(config.pipeline.model.perceptual_target_source)}, sort_keys=True))
