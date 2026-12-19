import types,unittest
from unittest.mock import patch
import torch
import gsplat.strategy.ops as ops
import gsplat.strategy.default as default
from lineage_witness import Witness,lineage_scope,compare_event_lineage,LineageRefused,_compare_recorded_events

R={k:'a'*64 for k in ('checkpoint_sha256','sidecar_sha256','metadata_sha256')}
R.update(component_digests_verified=True,first_rgb_verified=True,first_photo_loss_verified=True)
class Tests(unittest.TestCase):
    def model(self):return types.SimpleNamespace(strategy=object(),strategy_state={},gauss_params={'means':torch.nn.Parameter(torch.arange(9.).reshape(3,3))})
    def test_typed_clone_split_remove_lineage(self):
        model=self.model();w=Witness(model,R,'b'*64);roots=w.ids.copy()
        model.gauss_params['means']=torch.nn.Parameter(torch.zeros(4,3));w.record('duplicate',torch.tensor([False,True,False]),3,4)
        self.assertEqual(w.ids[:3],roots)
        before=w.ids.copy();model.gauss_params['means']=torch.nn.Parameter(torch.zeros(5,3));w.record('split',torch.tensor([True,False,False,False]),4,5)
        self.assertEqual(w.ids[:3],before[1:]);self.assertEqual(len(set(w.ids)),5)
        model.gauss_params['means']=torch.nn.Parameter(torch.zeros(4,3));w.record('remove',torch.tensor([False,True,False,False,False]),5,4)
        self.assertEqual(len(w.ids),4)
    def test_unobserved_replacement_and_bad_prefix(self):
        model=self.model();w=Witness(model,R,'b'*64);model.gauss_params['means']=torch.nn.Parameter(torch.zeros(3,3))
        with self.assertRaises(LineageRefused):w.boundary()
        with self.assertRaises(LineageRefused):Witness(self.model(),{},'b'*64)
        with self.assertRaises(LineageRefused):compare_event_lineage({'same_count':True},{'same_count':True})
    def test_conditional_comparison_requires_identical_state_and_nonzero_difference(self):
        keys=('prefix','source_sha256','lineage_sha256','field_sha256','rng_sha256','camera_queue_sha256','camera_sampler_sha256','train_cameras_sha256')
        a={k:'a'*64 for k in keys};b=dict(a)
        masks_a={'clone':torch.tensor([True,False]),'split':torch.tensor([False,False])}
        masks_b={'clone':torch.tensor([False,True]),'split':torch.tensor([False,False])}
        self.assertEqual(_compare_recorded_events(a,b,masks_a,masks_b)['clone'],2)
        for field in keys:
            bad=dict(b);bad[field]='b'*64
            with self.assertRaises(LineageRefused):_compare_recorded_events(a,bad,masks_a,masks_b)
        with self.assertRaises(LineageRefused):_compare_recorded_events(a,b,masks_a,masks_a)
        with self.assertRaises(LineageRefused):compare_event_lineage(a,b,masks_a,masks_b)
    def test_nested_parent_observer_preserves_lineage_aliases(self):
        from parent_observer import observe_parents,canonical_masks
        model=self.model();model.step=1100
        t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=model),_u2_restored_receipt=R)
        def duplicate(**kw):
            m=kw['mask'];p=kw['params'];p['means']=torch.nn.Parameter(torch.cat([p['means'],p['means'][m]]))
        def unused(**kw):raise AssertionError('unused')
        with patch.object(ops,'duplicate',duplicate),patch.object(default,'duplicate',duplicate),patch.object(ops,'split',unused),patch.object(default,'split',unused),patch.object(ops,'remove',unused),patch.object(default,'remove',unused),patch('lineage_witness.check_strategy',return_value='native'):
            with lineage_scope(t,'b'*64) as w:
                with observe_parents(model,1100) as obs:
                    ops.duplicate(params=model.gauss_params,mask=torch.tensor([True,False,False]))
                w.boundary();masks=canonical_masks(obs,(1,0))
                self.assertEqual(int(masks['clone'].sum()),1);self.assertEqual(len(w.ids),4)
    def test_scoped_actual_calls_and_separate_state(self):
        model=self.model();from gsplat.strategy.default import DefaultStrategy;model.strategy=DefaultStrategy();t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=model),_u2_restored_receipt=R)
        def duplicate(**kw):
            m=kw['mask'];p=kw['params'];p['means']=torch.nn.Parameter(torch.cat([p['means'],p['means'][m]]))
        def split(**kw):raise AssertionError('unused')
        def remove(**kw):raise AssertionError('unused')
        comps={k:'c'*64 for k in ('pipeline','optimizers','schedulers','scaler','strategy','camera_queue','camera_sampler','train_cameras','rng')}
        primitive=types.SimpleNamespace(component_digests=lambda _:comps,state_digest=lambda _: 'd'*64)
        with patch.object(ops,'duplicate',duplicate),patch.object(default,'duplicate',duplicate),patch.object(ops,'split',split),patch.object(default,'split',split),patch.object(ops,'remove',remove),patch.object(default,'remove',remove):
            with patch('lineage_witness.check_strategy',return_value='native'), lineage_scope(t,'b'*64) as w:
                ops.duplicate(params=model.gauss_params,mask=torch.tensor([True,False,False]));w.boundary();receipt=w.pre_event(primitive)
                self.assertEqual(receipt['field_sha256'],'c'*64);self.assertEqual(receipt['rng_sha256'],'c'*64);self.assertEqual(len(w.ids),4)
            self.assertIs(ops.duplicate,duplicate)
if __name__=='__main__':unittest.main()
