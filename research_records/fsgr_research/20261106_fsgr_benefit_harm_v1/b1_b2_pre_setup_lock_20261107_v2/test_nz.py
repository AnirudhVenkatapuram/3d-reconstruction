import ast,copy,importlib.util,sys,types,unittest
from unittest.mock import patch
import canonical_config as c
from compare import compare

def fake_factory_target():
    name='test_pinned_nz_provider';spec=importlib.util.spec_from_file_location(name,c.NZ_PROVIDER);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
    with patch.dict(sys.modules,{'release_gate':types.ModuleType('release_gate')}):spec.loader.exec_module(mod)
    original=mod.build;tree=ast.parse(c.NZ_PROVIDER.read_text());f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build');klass=next(n for n in f.body if isinstance(n,ast.ClassDef) and n.name=='NZDiagnosticTrainer')
    f.body=[klass,ast.Return(value=ast.Name(id='NZDiagnosticTrainer',ctx=ast.Load()))];ast.fix_missing_locations(tree);exec(compile(ast.Module(body=[f],type_ignores=[]),str(c.NZ_PROVIDER),'exec'),vars(mod))
    class Trainer:pass
    Trainer.__module__='fake_nz_trainer';mod.Trainer=Trainer;target=mod.build(None);mod.build=original
    trainer_mod=types.ModuleType('nerfstudio.engine.trainer');trainer_mod.Trainer=Trainer
    source_mod=types.ModuleType('fake_nz_trainer');source_mod.__file__='/fake/nzbase.py'
    return mod,target,trainer_mod,source_mod
class Tests(unittest.TestCase):
    def setUp(self):
        self.mod,self.target,self.trainer,self.source=fake_factory_target();self.patcher=patch.dict(sys.modules,{'nerfstudio.engine.trainer':self.trainer,'fake_nz_trainer':self.source});self.patcher.start();self.addCleanup(self.patcher.stop)
        old=c._file_sha;self.hashpatch=patch.object(c,'_file_sha',side_effect=lambda p:c.TRAINER_SHA if str(p)=='/fake/nzbase.py' else old(p));self.hashpatch.start();self.addCleanup(self.hashpatch.stop)
    def test_real_source_class(self):
        d=c.nz_target_descriptor(self.target);self.assertEqual(d['factory_source_sha256'],c.NZ_PROVIDER_SHA);self.assertFalse(d['execution_authority']);self.assertEqual(c.canonical(self.target),d)
    def test_wrong_base(self):
        self.trainer.Trainer=type('Fake',(),{})
        with self.assertRaises(ValueError):c.nz_target_descriptor(self.target)
    def test_wrong_provider_and_factory(self):
        self.mod.__file__='/fake/provider.py'
        with self.assertRaises(ValueError):c.nz_target_descriptor(self.target)
        self.mod.__file__=str(c.NZ_PROVIDER);self.mod.build=lambda s:None
        with self.assertRaises(ValueError):c.nz_target_descriptor(self.target)
    def test_spoofed_method_and_extra(self):
        captured=1
        def wrong(*args):return captured
        self.target.train=wrong
        with self.assertRaises(ValueError):c.nz_target_descriptor(self.target)
        self.target.extra=1
        with self.assertRaises(ValueError):c.nz_target_descriptor(self.target)
    def test_wrong_source_hash(self):
        with patch.object(c,'NZ_PROVIDER_SHA','0'*64):
            with self.assertRaises(ValueError):c.nz_target_descriptor(self.target)
    def test_other_locals_rejected(self):
        class Unknown:pass
        with self.assertRaises(ValueError):c.canonical(Unknown)
    def test_exact_comparison(self):
        target=c.nz_target_descriptor(self.target);p={'kind':'dataclass','class':'nerfstudio.engine.trainer.TrainerConfig','fields': [['_target',{'kind':'paused'}],['output_dir',{'kind':'path','value':'old'}],['other',{'x':1}]]};a=copy.deepcopy(p);a['fields'][0][1]=target;a['fields'][1][1]={'kind':'path','value':'new'}
        r={'_target':{'before':p['fields'][0][1],'after':target},'output_dir':{'before':p['fields'][1][1],'after':a['fields'][1][1]}}
        self.assertEqual(compare(p,a,r)['status'],'MATCH_NOT_RELEASE');a['fields'][2][1]['x']=2
        with self.assertRaises(ValueError):compare(p,a,r)
if __name__=='__main__':unittest.main()
