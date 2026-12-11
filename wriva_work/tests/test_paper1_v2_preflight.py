"""Reject scientifically invalid benchmark packs before spending GPU time."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image

MODULE=Path(__file__).parents[1]/'scripts'/'paper1_v2_run.py'
spec=importlib.util.spec_from_file_location('paper1_runner',MODULE)
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


class PreflightTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.pack=Path(self.tmp.name)
        (self.pack/'images').mkdir()
        self.data=dict(paper1_normalization=dict(center=[0,0,0],scale=1),camera_model='OPENCV',
                       train_filenames=['images/a.png'],val_filenames=['images/b.png'],test_filenames=['images/c.png'],
                       frames=[])
        for name in ['a','b','c']:
            Image.new('RGB',(16,12)).save(self.pack/f'images/{name}.png')
            self.data['frames'].append(dict(file_path=f'images/{name}.png',w=16,h=12,
                 transform_matrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]))

    def tearDown(self):
        self.tmp.cleanup()

    def check(self,data=None,track='heldout'):
        (self.pack/'transforms.json').write_text(json.dumps(data or self.data))
        return runner.preflight(self.pack,track)

    def test_disjoint_holdout_and_reconstruction_inclusion(self):
        self.assertEqual(self.check()['train_eval_overlap'],0)
        with self.assertRaisesRegex(ValueError,'every scored'):
            self.check(track='reconstruction')
        self.data['train_filenames'] += ['images/b.png','images/c.png']
        self.assertEqual(self.check(track='reconstruction')['train_eval_overlap'],2)
        with self.assertRaisesRegex(ValueError,'appear in training'):
            self.check()

    def test_rejects_per_source_undistortion_and_wrong_grid(self):
        self.data['frames'][0]['k1']=0.01
        with self.assertRaisesRegex(ValueError,'zero distortion'):
            self.check()
        self.data['frames'][0]['k1']=0
        self.data['frames'][0]['w']=15
        with self.assertRaisesRegex(ValueError,'grid mismatch'):
            self.check()

    def test_rejects_missing_camera_and_unfrozen_normalization(self):
        self.data['test_filenames']=['images/absent.png']
        with self.assertRaisesRegex(ValueError,'Missing test'):
            self.check()
        self.data.pop('paper1_normalization')
        with self.assertRaisesRegex(ValueError,'frozen master'):
            self.check()

    def test_source_pixel_changes_change_ledger(self):
        old=self.check()['images'][0]['sha256']
        Image.new('RGB',(16,12),(255,0,0)).save(self.pack/'images/a.png')
        self.assertNotEqual(old,self.check()['images'][0]['sha256'])

if __name__=='__main__':
    unittest.main()
