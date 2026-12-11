"""CPU fake-config checks; no actual trainer, model, or GPU setup."""
from types import SimpleNamespace
import unittest
from provider import build, validate_recipe


def config():
    model = SimpleNamespace(enable_perceptual_loss=True, beta=1e-5, use_absgrad=True,
        perceptual_target_source='matched_gt', perceptual_token_layer=-1,
        perceptual_render_size=518, perceptual_every_n_steps=1,
        saliency_weighted_l1=False, densify_saliency_lambda=0., max_gaussians=0,
        feature_cache_dir='cache', vggt_checkpoint='teacher')
    return SimpleNamespace(machine=SimpleNamespace(seed=42), max_num_iterations=28999,
        mixed_precision=False, use_grad_scaler=False, pipeline=SimpleNamespace(model=model))


class ProviderTest(unittest.TestCase):
    def test_unreleased(self):
        with self.assertRaisesRegex(RuntimeError, 'NOT RELEASED'): build({})
    def test_valid_and_corrupted_configs(self):
        spec = dict(arm='C10', context='off', seed=42)
        cfg = config()
        validate_recipe(cfg, spec)
        cfg.pipeline.model.beta = 0
        with self.assertRaisesRegex(RuntimeError, 'model settings'): validate_recipe(cfg, spec)
        cfg = config()
        cfg.use_grad_scaler = True
        with self.assertRaisesRegex(RuntimeError, 'scaler'): validate_recipe(cfg, spec)
    def test_map_and_arm_refused(self):
        for arm, context in [('C10', 'on'), ('N', 'off')]:
            with self.assertRaises(RuntimeError): validate_recipe(config(), dict(arm=arm, context=context, seed=42))


if __name__ == '__main__': unittest.main()
