import types,unittest
from unittest.mock import patch
import torch
import gsplat.strategy.ops as ops
import gsplat.strategy.default as default
from parent_observer import observe_parents,canonical_masks,ObservationRefused,compare_a_t

class Tests(unittest.TestCase):
    def test_observe_actual_passed_masks_and_restore_order(self):
        model=types.SimpleNamespace(step=1100,gauss_params={'means':torch.zeros(3,3)});calls=[]
        def duplicate(**kw):calls.append(('duplicate',id(kw['mask'])))
        def split(**kw):calls.append(('split',id(kw['mask'])))
        clone=torch.tensor([True,False,False]);sp=torch.tensor([False,True,False,False])
        with patch.object(ops,'duplicate',duplicate),patch.object(default,'duplicate',duplicate),patch.object(ops,'split',split),patch.object(default,'split',split):
            with observe_parents(model,1100) as record:
                default.duplicate(params=model.gauss_params,mask=clone)
                ops.split(params=model.gauss_params,mask=sp)
            self.assertIs(ops.duplicate,duplicate);self.assertIs(default.split,split)
        self.assertEqual(calls,[('duplicate',id(clone)),('split',id(sp))])
        result=canonical_masks(record,(1,1));self.assertTrue(torch.equal(result['clone'],clone));self.assertTrue(torch.equal(result['split'],sp[:3]))
    def test_unverified_lineage_comparison_refused(self):
        with self.assertRaises(ObservationRefused):compare_a_t({'lineage_verified':True},{'lineage_verified':True})
    def test_counts_and_child_slots_fail_closed(self):
        obs={'initial_population':2,'operations':[{'kind':'split','mask':torch.tensor([False,False,True])}]}
        with self.assertRaises(ObservationRefused):canonical_masks(obs,(1,1))
        empty=canonical_masks({'initial_population':2,'operations':[]},(0,0));self.assertFalse(empty['clone'].any())
        with self.assertRaises(ObservationRefused):canonical_masks({'initial_population':2,'operations':[]},(1,0))
if __name__=='__main__':unittest.main()
