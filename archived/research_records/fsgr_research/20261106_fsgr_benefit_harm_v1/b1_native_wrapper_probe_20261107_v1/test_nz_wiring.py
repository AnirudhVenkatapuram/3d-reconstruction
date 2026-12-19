import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import launch_authority
import probe_nz
import provider_nz
import release_gate
import source_guard


class Native: pass
class Wrapper: pass


def config(arm):
    model = SimpleNamespace(_target=Native if arm == 'N' else Wrapper, use_absgrad=True,
        enable_perceptual_loss=False, beta=0., saliency_weighted_l1=False,
        densify_saliency_lambda=0., max_gaussians=0, feature_cache_dir=None)
    return SimpleNamespace(machine=SimpleNamespace(seed=42), max_num_iterations=28999,
                           mixed_precision=False, use_grad_scaler=False, pipeline=SimpleNamespace(model=model))


class WiringTest(unittest.TestCase):
    def test_true_native_vs_disabled_wrapper_recipe(self):
        for arm in ('N', 'Z'): provider_nz.validate_recipe(config(arm), {'arm': arm, 'context': 'off', 'seed': 42}, Native, Wrapper)
        bad = config('Z'); bad.pipeline.model.enable_perceptual_loss = True
        with self.assertRaisesRegex(RuntimeError, 'disable feature'): provider_nz.validate_recipe(bad, {'arm': 'Z', 'context': 'off', 'seed': 42}, Native, Wrapper)
        bad = config('N'); bad.pipeline.model._target = Wrapper
        with self.assertRaisesRegex(RuntimeError, 'target class'): provider_nz.validate_recipe(bad, {'arm': 'N', 'context': 'off', 'seed': 42}, Native, Wrapper)

    def test_source_wiring_and_default_blocks(self):
        root = Path(__file__).resolve().parent
        pins = {str((root/(name+'.py')).resolve()): release_gate.sha256(root/(name+'.py'))
                for name in (*source_guard.MODULES, 'provider_nz', 'legacy_config_worker')}
        self.assertEqual(source_guard.verify({'source_and_input_sha256': pins}, root/'provider_nz.py')['status'], 'SOURCE_WIRING_ONLY')
        draft = json.loads((root/'SOURCE_LOCK_DRAFT_v1.json').read_text())
        self.assertEqual(draft['status'], 'DRAFT_NOT_RELEASED')
        for path, expected in draft['source_and_input_sha256'].items():
            self.assertEqual(release_gate.sha256(path), expected)
        self.assertIsNone(launch_authority.MASTER_RELEASE_RECEIPT_SHA256)
        self.assertFalse(provider_nz.PROVIDER_IMPLEMENTATION_READY); self.assertFalse(probe_nz.PROBE_IMPLEMENTATION_READY)
        pins[str((root/'provider_nz.py').resolve())] = '0'*64
        with self.assertRaisesRegex(RuntimeError, 'source not frozen'):
            source_guard.verify({'source_and_input_sha256': pins}, root/'provider_nz.py')

    def test_release_gate_accepts_only_nz_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); source = root/'dummy'; source.write_text('source')
            spec = {'status': 'FROZEN_B2_CORRECTNESS', 'phase': 'B2_CORRECTNESS', 'start_step': 1001, 'steps': 1,
                    'arm': 'N', 'context': 'off', 'capture': 't02', 'seed': 42, 'repeat': 0,
                    'task_id': 'B2_t02_s42_r0_N_off_splatfacto_vggt', 'max_gpu_seconds': 10,
                    'source_and_input_sha256': {str(source): release_gate.sha256(source)}}
            specfile = root/'spec.json'; specfile.write_text(json.dumps(spec))
            receipt = root/'receipt.json'; receipt.write_text(json.dumps({'decision': 'PASS_B1_RELEASE_B2_CORRECTNESS_ONLY', 'spec_sha256': release_gate.sha256(specfile)}))
            with patch.object(launch_authority, 'MASTER_RELEASE_RECEIPT_SHA256', release_gate.sha256(receipt)):
                self.assertEqual(release_gate.check(receipt, specfile)[0]['arm'], 'N')
                spec['arm'] = 'C10'; specfile.write_text(json.dumps(spec))
                receipt.write_text(json.dumps({'decision': 'PASS_B1_RELEASE_B2_CORRECTNESS_ONLY', 'spec_sha256': release_gate.sha256(specfile)}))
                with patch.object(launch_authority, 'MASTER_RELEASE_RECEIPT_SHA256', release_gate.sha256(receipt)):
                    with self.assertRaisesRegex(RuntimeError, 'unsupported correctness arm'): release_gate.check(receipt, specfile)


if __name__ == '__main__': unittest.main()
