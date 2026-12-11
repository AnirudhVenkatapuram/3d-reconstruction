import ast,copy,importlib.util,sys,types,unittest
from unittest.mock import patch
import canonical_config as c
from compare import compare

def fake_factory_target():
    name='test_pinned_provider';spec=importlib.util.spec_from_file_location(name,c.PROVIDER);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    original=mod.build
    tree=ast.parse(c.PROVIDER.read_text());f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build');klass=next(n for n in f.body if isinstance(n,ast.ClassDef) and n.name=='B2DiagnosticTrainer')
    f.body=[klass,ast.Return(value=ast.Name(id='B2DiagnosticTrainer',ctx=ast.Load()))];ast.fix_missing_locations(tree)
    truncated=ast.Module(body=[f],type_ignores=[]);exec(compile(truncated,str(c.PROVIDER),'exec'),vars(mod))
    class Trainer:pass
    Trainer.__module__='fake_trainer';mod.Trainer=Trainer
    target=mod.build(None);mod.build=original
    trainer_mod=types.ModuleType('nerfstudio.engine.trainer');trainer_mod.Trainer=Trainer
    source_mod=types.ModuleType('fake_trainer');source_mod.__file__='/fake/base.py'
    return mod,target,trainer_mod,source_mod
class Tests(unittest.TestCase):
    def setUp(self):
        self.mod,self.target,self.trainer,self.source=fake_factory_target();self.patcher=patch.dict(sys.modules,{'nerfstudio.engine.trainer':self.trainer,'fake_trainer':self.source});self.patcher.start();self.addCleanup(self.patcher.stop)
        old=c._file_sha
        self.hashpatch=patch.object(c,'_file_sha',side_effect=lambda p:c.TRAINER_SHA if str(p)=='/fake/base.py' else old(p));self.hashpatch.start();self.addCleanup(self.hashpatch.stop)
    def test_actual_source_class_and_factory(self):
        d=c.active_target_descriptor(self.target);self.assertEqual(d['factory_source_sha256'],c.PROVIDER_SHA);self.assertFalse(d['execution_authority']);self.assertEqual(c.canonical(self.target),d)
    def test_spoofed_method_and_extra(self):
        self.target.train=lambda *a:None
        with self.assertRaises(ValueError):c.active_target_descriptor(self.target)
        self.mod,self.target,_,_=fake_factory_target();self.target.extra=1
        with self.assertRaises(ValueError):c.active_target_descriptor(self.target)
    def test_closure_rejected(self):
        captured=1
        def replacement(*args):return captured
        self.target.train=replacement
        with self.assertRaises(ValueError):c.active_target_descriptor(self.target)
    def test_fake_base_rejected(self):
        self.trainer.Trainer=type('Fake',(),{})
        with self.assertRaises(ValueError):c.active_target_descriptor(self.target)
    def test_factory_spoof_and_unsupported(self):
        self.mod.build=lambda s:None
        with self.assertRaises(ValueError):c.active_target_descriptor(self.target)
        with self.assertRaises(ValueError):c.canonical(lambda:None)
    def test_only_exact_replacements(self):
        target=c.active_target_descriptor(self.target);p={'kind':'dataclass','class':'nerfstudio.engine.trainer.TrainerConfig','fields': [['_target',{'kind':'paused'}],['output_dir',{'kind':'path','value':'old'}],['nested',{'x':1}]]};a=copy.deepcopy(p);a['fields'][0][1]=target;a['fields'][1][1]={'kind':'path','value':'new'}
        replacements={'_target':{'before':p['fields'][0][1],'after':target},'output_dir':{'before':p['fields'][1][1],'after':a['fields'][1][1]}}
        self.assertEqual(compare(p,a,replacements)['status'],'MATCH_NOT_RELEASE');a['fields'][2][1]['x']=2
        with self.assertRaises(ValueError):compare(p,a,replacements)
if __name__=='__main__':unittest.main()
