import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch
import canonical_config as c


@dataclasses.dataclass
class Wrapper:
    target:object
    value:float


def fake_factory_target(root):
    """Run pinned prepare() with synthetic files/dependencies, no Trainer setup."""
    from nerfstudio.engine.trainer import Trainer
    name='b2_pinned_factory_fixture'
    spec=importlib.util.spec_from_file_location(name,c.BUILDER)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    prefix=root/'prefix';prefix.mkdir();checkpoint=root/'checkpoint.ckpt';checkpoint.write_bytes(b'fixture')
    (prefix/'sidecar.pt').write_bytes(b'fixture')
    meta={'step':1000,'next_step':1001,'checkpoint':str(checkpoint),
          'checkpoint_sha256':'b'*64,'sidecar_sha256':'c'*64}
    (prefix/'paired_prefix.json').write_text(json.dumps(meta))
    model=NS(use_absgrad=True,enable_perceptual_loss=True,beta=1e-5,perceptual_target_source='matched_gt',
             perceptual_token_layer=-1,perceptual_render_size=518,perceptual_every_n_steps=1,
             saliency_weighted_l1=False,densify_saliency_lambda=0.,feature_cache_dir='cache',vggt_checkpoint='teacher')
    config=NS(pipeline=NS(model=model),mixed_precision=False,use_grad_scaler=False,machine=NS(seed=42),
              max_num_iterations=28999,load_checkpoint=checkpoint,output_dir=None,_target=None)
    legacy=type('SyntheticOldPaused',(Trainer,),{})
    old=NS(config=config,trainer_class=legacy)
    row={'prefixdir':str(prefix),'prefix_metadata_sha256':'a'*64,'source_plan':'unused','source_plan_sha256':'d'*64}
    campaign=ModuleType('campaign_worker');campaign.task_row=lambda *args:row
    integrated=ModuleType('integrated_driver');integrated.prepare=lambda *args,**kwargs:old
    pinned=ModuleType('pinned_driver');pinned.validate_source_plan=lambda *args:root
    pinned.load_runtime_dependencies=lambda *args:NS(primitives=None)
    prefixmod=ModuleType('real_prefix_restore');prefixmod.make_real_prefix_verifier=lambda *args,**kwargs:None
    fake_hashes={str(module.DRAFT):module.DRAFT_SHA,str(module.LEGACY/'SOURCE_PIN.json'):module.LEGACY_MANIFEST_SHA,
                 str(prefix/'paired_prefix.json'):'a'*64,str(checkpoint):'b'*64,str(prefix/'sidecar.pt'):'c'*64}
    path_before=list(sys.path)
    try:
        with patch.dict(sys.modules,{'campaign_worker':campaign,'integrated_driver':integrated,
                                     'pinned_driver':pinned,'real_prefix_restore':prefixmod}), \
             patch.object(module,'sha',side_effect=lambda p:fake_hashes[str(p)]), \
             patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':''}):
            _,target,_,receipt=module.prepare('t02',42,'C10')
    finally:
        sys.path[:]=path_before
    return module,target,receipt


class SerializerTests(unittest.TestCase):
    def test_pinned_factory_target_produces_source_descriptor(self):
        with tempfile.TemporaryDirectory() as td:
            module,target,receipt=fake_factory_target(Path(td))
            self.assertEqual(receipt['hard_block_tests'],['setup','train_iteration','train'])
            description=c.paused_target_descriptor(target)
            self.assertEqual(description['kind'],'source_pinned_factory_target')
            self.assertEqual(description['factory_source_sha256'],c.BUILDER_SHA)
            self.assertEqual(description['trainer_base_source_sha256'],c.TRAINER_SHA)
            self.assertFalse(description['execution_authority'])
            value=c.canonical(Wrapper(target=target,value=.25))
            self.assertEqual(value['fields'][0][1],description)

    def test_spoofed_source_method_and_closure_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            module,target,_=fake_factory_target(Path(td));old_file=module.__file__
            module.__file__=str(Path(td)/'spoof.py')
            with self.assertRaisesRegex(ValueError,'module source'):c.paused_target_descriptor(target)
            module.__file__=old_file
            original=target.setup;target.setup=lambda self,*args,**kwargs:None
            with self.assertRaisesRegex(ValueError,'method/closure'):c.paused_target_descriptor(target)
            target.setup=original
            hidden='closed'
            def closed(self,*args,**kwargs):return hidden
            target.setup=closed
            with self.assertRaisesRegex(ValueError,'method/closure'):c.paused_target_descriptor(target)
            target.setup=original
            spoof=type('B2PausedTrainer',(object,),{'__module__':target.__module__,
                'setup':target.setup,'train_iteration':target.train_iteration,'train':target.train})
            spoof.__qualname__=target.__qualname__
            with self.assertRaisesRegex(ValueError,'base or source'):c.paused_target_descriptor(spoof)
            target.extra='unreviewed'
            with self.assertRaisesRegex(ValueError,'attributes'):c.paused_target_descriptor(target)

    def test_other_local_callables_and_general_unsupported_values_rejected(self):
        class Other:pass
        with self.assertRaisesRegex(ValueError,'unapproved local'):c.canonical(Wrapper(Other,.5))
        with self.assertRaisesRegex(ValueError,'unapproved local'):c.canonical(Wrapper(lambda:None,.5))
        shared=[]
        with self.assertRaisesRegex(ValueError,'shared'):c.canonical([shared,shared])
        with self.assertRaisesRegex(ValueError,'nonfinite'):c.canonical(float('nan'))
        with self.assertRaisesRegex(ValueError,'opaque'):c.canonical({1,2})
        cycle=[];cycle.append(cycle)
        with self.assertRaisesRegex(ValueError,'cycle'):c.canonical(cycle)
        with self.assertRaisesRegex(ValueError,'keys must be strings'):c.canonical({1:'x'})
        obj=Wrapper(int,.5);obj.extra='untracked'
        with self.assertRaisesRegex(ValueError,'dynamic'):c.canonical(obj)
        self.assertEqual(c.digest({'a':1,'b':2}),c.digest({'b':2,'a':1}))
        self.assertNotEqual(c.digest([1,2]),c.digest((1,2)))


if __name__=='__main__':unittest.main()
