import json,tempfile,types,unittest
from pathlib import Path
from audited_sources import load_audited_sources,bind_inputs_to_model

class Tests(unittest.TestCase):
    def test_real_frozen_metadata_and_train_context(self):
        for capture,count in [('t02',85),('t04',255)]:
            data=load_audited_sources(capture)
            self.assertEqual(len(data['train_stems']),count)
            self.assertTrue(data['attention_dir'].is_dir())
            self.assertTrue(data['teacher_token_cache_verified'])
            self.assertFalse(data['historical_teacher_weights_hash_verified'])
            self.assertFalse(data['token_context_independently_verified'])
            self.assertTrue(all(len(v)==4 and v[0]==k for k,v in data['context_membership'].items()))
            cfg=types.SimpleNamespace(); self.assertIn('VGGT-1B',bind_inputs_to_model(cfg,'A',data).vggt_checkpoint)
            for arm in ['S','F','R','FA']:
                cfg=bind_inputs_to_model(types.SimpleNamespace(),arm,data)
                self.assertEqual(cfg.perceptual_target_source,'matched_gt')
                self.assertEqual(cfg.perceptual_token_layer,-1)
                self.assertEqual(cfg.feature_cache_dir,str(data['feature_cache_dir']))
    def test_receipt_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'receipt.json';p.write_text('{}')
            with self.assertRaises(RuntimeError):load_audited_sources('t02',receipt=p)
    def test_unknown_capture_rejected(self):
        with self.assertRaises(ValueError):load_audited_sources('else')

if __name__=='__main__':unittest.main()
