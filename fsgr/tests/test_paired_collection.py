"""Reject scientifically unmatched forks even when metric files exist."""
import copy
import importlib.util
from pathlib import Path
import sys

import pytest

scripts = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location('paired_collection', scripts / 'collect_paired_free_space.py')
collection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collection)


def complete_fork():
    prefix = dict(gpu='NVIDIA RTX A6000', component_digests={'optimizer': 'adam', 'camera_queue': 'queue'},
                  first_forward={'rgb': 'pixels', 'camera': 'pose', 'free_space_points': 'points'}, checkpoint_sha256='checkpoint')
    audit = dict(initial_step=1001, final_step=29999, reporting_test_scored=False, training_only_teacher=True,
                 initial_parameters_identical_to_native=True, restored_component_digests=copy.deepcopy(prefix['component_digests']),
                 stats=dict(sampler_rng_unchanged=True, full_strength_seen=True))
    first = dict(first_forward_matches_prefix=True, first_forward=copy.deepcopy(prefix['first_forward']), checkpoint_sha256='checkpoint')
    metric = dict(dreamsim_source=dict(dreamsim_type='open_clip_vitb32', dreamsim_version='0.2.1', parameter_sha256={'model': 'weights'}),
                  per_image=[dict(image_stem='view', ground_truth_sha256='reference_pixels')])
    return dict(prefix=prefix, audit=audit, first=first, metric=metric, environment={'gpu': 'NVIDIA RTX A6000'}, reference=copy.deepcopy(metric))


@pytest.mark.parametrize('component', ['optimizer', 'camera_queue'])
def test_metrics_cannot_hide_different_resume_state(component):
    data = complete_fork()
    collection.verify_fork(**data)
    data['audit']['restored_component_digests'][component] = 'wrong'
    with pytest.raises(RuntimeError, match='Shared training state'):
        collection.verify_fork(**data)


def test_same_metric_name_does_not_hide_changed_weights_or_targets():
    data = complete_fork()
    data['metric']['dreamsim_source']['parameter_sha256']['model'] = 'other_weights'
    with pytest.raises(RuntimeError, match='DreamSim parameters'):
        collection.verify_fork(**data)
    data = complete_fork()
    data['metric']['per_image'][0]['ground_truth_sha256'] = 'other_reference_pixels'
    with pytest.raises(RuntimeError, match='target pixels'):
        collection.verify_fork(**data)


def test_resume_cannot_score_prefix_as_final_model():
    data = complete_fork()
    data['audit']['final_step'] = 1000
    with pytest.raises(RuntimeError, match='iteration range'):
        collection.verify_fork(**data)
