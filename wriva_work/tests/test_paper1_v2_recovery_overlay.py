import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).resolve().parents[1]/'scripts/paper1_v2_overlay_recovery.py'
spec = importlib.util.spec_from_file_location('overlay',path)
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)


class OverlayTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name)
        self.old=dict(cell_id='a',scene='t02',budget=100,track='heldout',pose_source='wriva',
            renderer='splatfacto',seed=42,iterations=30000,scoring_filenames=['images/a.png'],output=str(root/'old'))
        self.new=dict(self.old,output=str(root/'new'))

    def test_preserves_base_and_records_attempt_lineage(self):
        base={'cells':[self.old]}; original=copy.deepcopy(base)
        result=overlay.merge(base,[{'cells':[self.new]}])
        self.assertEqual(base,original)
        self.assertEqual(result['cells'][0]['prior_attempt_output'],self.old['output'])

    def test_rejects_changed_condition_or_targets(self):
        for key,value in [('seed',44),('iterations',100),('scoring_filenames',['images/b.png'])]:
            with self.assertRaises(ValueError):overlay.merge({'cells':[self.old]},[{'cells':[dict(self.new,**{key:value})]}])

    def test_never_replaces_a_successful_run(self):
        metric=Path(self.old['output'])/'evaluation/metrics_dreamsim.json'
        metric.parent.mkdir(parents=True);metric.write_text('{}')
        with self.assertRaises(ValueError):overlay.merge({'cells':[self.old]},[{'cells':[self.new]}])


if __name__ == '__main__':unittest.main()
