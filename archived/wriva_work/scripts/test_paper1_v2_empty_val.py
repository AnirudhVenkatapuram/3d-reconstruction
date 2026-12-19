"""Empty validation must not relax explicit splits or held-out training safety."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from paper1_v2_run import preflight as original_preflight
from paper1_v2_run_empty_val import preflight


class EmptyValidationTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        (self.root/'images').mkdir()
        frames=[]
        for name in ['train','scored']:
            Image.new('RGB',(2,2),(128,128,128)).save(self.root/'images'/f'{name}.png')
            frames.append(dict(file_path=f'images/{name}.png',transform_matrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                               camera_model='OPENCV',w=2,h=2,fl_x=2,fl_y=2,cx=1,cy=1))
        self.data=dict(paper1_normalization={'center':[0,0,0],'scale':1,'orientation':'original_WRIVA_axes'},
                       frames=frames,train_filenames=['images/train.png'],val_filenames=[],test_filenames=['images/scored.png'])
        self.write()
    def tearDown(self): self.temp.cleanup()
    def write(self): (self.root/'transforms.json').write_text(json.dumps(self.data))
    def test_only_empty_validation_guard_changes(self):
        with self.assertRaisesRegex(ValueError,'nonempty explicit val_filenames'):original_preflight(self.root,'heldout')
        result=preflight(self.root,'heldout')
        self.assertEqual(result['counts'],{'train':1,'val':0,'test':1});self.assertEqual(result['train_eval_overlap'],0)
    def test_explicit_validation_and_nonempty_train_test_still_required(self):
        baseline=copy.deepcopy(self.data)
        for key in ['train_filenames','test_filenames']:
            self.data=copy.deepcopy(baseline);self.data[key]=[];self.write()
            with self.assertRaisesRegex(ValueError,f'nonempty explicit {key}'):preflight(self.root,'heldout')
        self.data=copy.deepcopy(baseline);del self.data['val_filenames'];self.write()
        with self.assertRaisesRegex(ValueError,'Require explicit val_filenames'):preflight(self.root,'heldout')
    def test_heldout_target_exclusion_unchanged(self):
        self.data['train_filenames'].append('images/scored.png');self.write()
        with self.assertRaisesRegex(ValueError,'Held-out evaluation views appear in training'):preflight(self.root,'heldout')
        self.assertEqual(preflight(self.root,'reconstruction')['train_eval_overlap'],1)


if __name__=='__main__':unittest.main()
