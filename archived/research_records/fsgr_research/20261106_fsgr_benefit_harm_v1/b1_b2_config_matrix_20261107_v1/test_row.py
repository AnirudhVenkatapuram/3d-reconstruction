from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from row import inspect_config, sha


class RowTest(unittest.TestCase):
    def setUp(self):
        self.native = type('Native', (), {'__module__':'test_row'})
        self.wrapper = type('Wrapper', (), {'__module__':'test_row'})
        self.expected = {'native_target':'test_row.Native', 'wrapper_target':'test_row.Wrapper',
            'native_source_dir':str(Path(__file__).parent), 'native_source_sha256':sha(__file__), 'teacher_checkpoint':'/teacher',
            'captures':{'t02':{'pack':'/pack', 'token_cache':'/cache',
                        'frozen_source_dir':str(Path(__file__).parent), 'wrapper_source_sha256':sha(__file__)}}}
        self.model = NS(_target=self.wrapper,max_gaussians=0,densify_saliency_lambda=0.,
            enable_perceptual_loss=True,beta=1e-5,perceptual_target_source='matched_gt',
            perceptual_token_layer=-1,perceptual_render_size=518,perceptual_every_n_steps=1,
            saliency_weighted_l1=False,feature_cache_dir='/cache',vggt_checkpoint='/teacher',use_absgrad=True,
            guidance_mode='activation')
        self.config = NS(pipeline=NS(model=self.model,datamanager=NS(dataparser=NS(data='/pack',downscale_factor=1))),
                         machine=NS(seed=42),max_num_iterations=28999,load_checkpoint='/checkpoint')
        self.mock = patch('row.inspect.getfile', return_value=__file__); self.mock.start(); self.addCleanup(self.mock.stop)

    def inspect(self, arm='C10'): return inspect_config(self.config, 't02',42,arm,self.expected)

    def test_valid_feature_and_native(self):
        self.assertEqual(self.inspect()[1], [])
        self.model._target=self.native
        self.assertEqual(self.inspect('N')[1], [])

    def test_disabled_wrapper(self):
        self.model.enable_perceptual_loss=False; self.model.beta=0; self.model.feature_cache_dir=None
        self.assertEqual(self.inspect('Z')[1], [])
        self.model.beta=1e-5
        self.assertTrue(any('disabled' in x for x in self.inspect('Z')[1]))

    def test_bad_cap_lambda_and_wrong_target_are_reported(self):
        self.model.max_gaussians=10; self.model.densify_saliency_lambda=.25; self.model._target=self.native
        issues=self.inspect()[1]
        self.assertTrue(any('max_gaussians' in x for x in issues))
        self.assertTrue(any('lambda' in x for x in issues))
        self.assertTrue(any('target' in x for x in issues))

    def test_wrong_pack_cache_or_teacher(self):
        self.config.pipeline.datamanager.dataparser.data='/wrong'
        self.model.feature_cache_dir='/other'; self.model.vggt_checkpoint='/other'
        issues=self.inspect()[1]
        for needle in ('training pack', 'cache path', 'teacher checkpoint'):
            self.assertTrue(any(needle in x for x in issues))


if __name__ == '__main__': unittest.main()
