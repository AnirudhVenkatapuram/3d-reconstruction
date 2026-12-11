import ast,hashlib,importlib.util,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import canonical_config as c

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def target_from_source(path,kind):
    name='fake_v4_'+kind;ms=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(ms);sys.modules[name]=mod
    with patch.dict(sys.modules,{'release_gate':types.ModuleType('release_gate')}):ms.loader.exec_module(mod)
    original=mod.build;tree=ast.parse(Path(path).read_text());f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='build');clsname={'C':'B2DiagnosticTrainer','NZ':'NZDiagnosticTrainer'}[kind];cls=next(x for x in f.body if isinstance(x,ast.ClassDef) and x.name==clsname);f.body=[cls,ast.Return(value=ast.Name(id=clsname,ctx=ast.Load()))];ast.fix_missing_locations(tree);exec(compile(ast.Module(body=[f],type_ignores=[]),str(path),'exec'),vars(mod))
    class Trainer:pass
    Trainer.__module__='fake_trainer_v4';mod.Trainer=Trainer;target=mod.build(None);mod.build=original
    return mod,target,Trainer
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.dir=Path(self.tmp.name);self.spec=json.loads(c.SPEC_PATH.read_text());self.base=self.dir/'trainer.py';self.base.write_text('fake trainer base source');self.spec['trainer']={'path':str(self.base),'sha256':digest(self.base)};self.path=self.dir/'source_spec.json';self.write_spec();self.p=patch.object(c,'SPEC_PATH',self.path);self.p.start();self.addCleanup(self.p.stop);self.anchor=patch.object(c,'TRUSTED_SPEC_SHA256',digest(self.path));self.anchor.start();self.addCleanup(self.anchor.stop)
    def write_spec(self):self.path.write_text(json.dumps(self.spec))
    def with_target(self,kind):
        mod,target,Trainer=target_from_source(self.spec['providers'][kind]['path'],kind);base=types.ModuleType('fake_trainer_v4');base.__file__=str(self.base);t=types.ModuleType('nerfstudio.engine.trainer');t.Trainer=Trainer
        return mod,target,patch.dict(sys.modules,{'fake_trainer_v4':base,'nerfstudio.engine.trainer':t})
    def test_both_actual_v4_sources(self):
        for kind in ('C','NZ'):
            mod,target,patcher=self.with_target(kind)
            with patcher,c.source_authority():
                d=c.canonical(target);self.assertEqual(d['factory_source_sha256'],self.spec['providers'][kind]['sha256']);self.assertFalse(d['execution_authority'])
    def test_absent_authority_and_untrusted_spec(self):
        mod,target,p=self.with_target('C')
        with p:
            with self.assertRaises(RuntimeError):c.canonical(target)
            self.path.write_text('{}')
            with self.assertRaises(ValueError):
                with c.source_authority():pass
    def test_factory_and_method_spoof(self):
        mod,target,p=self.with_target('C')
        with p,c.source_authority():
            original=mod.build;mod.build=lambda s:None
            with self.assertRaises(ValueError):c.canonical(target)
            mod.build=original;target.train=lambda *a:None
            with self.assertRaises(ValueError):c.canonical(target)
    def test_wrong_module_and_base(self):
        mod,target,p=self.with_target('NZ')
        with p,c.source_authority():
            mod.__file__='/not/approved.py'
            with self.assertRaises(ValueError):c.canonical(target)
            mod.__file__=self.spec['providers']['NZ']['path'];sys.modules['nerfstudio.engine.trainer'].Trainer=type('Spoof',(),{})
            with self.assertRaises(ValueError):c.canonical(target)
    def test_authority_mutation(self):
        mod,target,p=self.with_target('C')
        with p,c.source_authority():
            self.path.write_text('{}')
            with self.assertRaises(ValueError):c.canonical(target)
    def test_provider_mutation(self):
        src=Path(self.spec['providers']['C']['path']);copy=self.dir/'provider_copy.py';copy.write_bytes(src.read_bytes());self.spec['providers']['C']={'path':str(copy),'sha256':digest(copy)};self.write_spec()
        with patch.object(c,'TRUSTED_SPEC_SHA256',digest(self.path)):
            mod,target,p=self.with_target('C')
            with p,c.source_authority():
                copy.write_text(copy.read_text()+'\n# changed')
                with self.assertRaises(ValueError):c.canonical(target)
    def test_opaque_unapproved(self):
        with self.assertRaises(ValueError):c.canonical(object())
        with self.assertRaises(ValueError):c.canonical(lambda:None)
if __name__=='__main__':unittest.main()
