import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import runner

class TestControlPlane(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.probe = {'id':'probe-1', 'kind':'restore', 'scene':'t02', 'seed':42, 'max_gpu_seconds':60}
        self.manifest = {'phase':'U2', 'mode':'correctness', 'probes':[self.probe]}
        self.refresh()
    def write(self, name, obj):
        path = self.root / name
        raw = json.dumps(obj, sort_keys=True).encode()
        path.write_bytes(raw)
        return str(path), hashlib.sha256(raw).hexdigest()
    def refresh(self):
        mp,mh = self.write('manifest.json', self.manifest)
        sp,sh = self.write('spec.json', {'phase':'U2', 'mode':'correctness', 'frozen':True, 'manifest_sha256':mh, 'scenes':['t02'], 'seeds':[42]})
        rp,rh = self.write('release.json', {'phase':'U2', 'decision':'CORRECTNESS_RELEASE', 'issuer':'master', 'spec_sha256':sh, 'manifest_sha256':mh})
        self.args = (sp,sh,mp,mh,rp,rh,'correctness')
    def test_valid_input_does_not_run(self):
        runner.validate(*self.args)
        names = ('spec','spec-sha256','manifest','manifest-sha256','release','release-sha256','mode')
        args = [item for name, value in zip(names, self.args) for item in ('--'+name,value)]
        with self.assertRaises(runner.RuntimeUnavailable): runner.main(args)
    def test_science_mode_rejected(self):
        with self.assertRaises(runner.Rejected): runner.validate(*self.args[:-1], 'full-fit')
    def test_changed_file_rejected(self):
        Path(self.args[2]).write_text('{}')
        with self.assertRaises(runner.Rejected): runner.validate(*self.args)
    def test_release_must_bind_spec(self):
        rp,rh = self.write('release.json', {'phase':'U2','decision':'CORRECTNESS_RELEASE','issuer':'master','spec_sha256':'0'*64,'manifest_sha256':self.args[3]})
        with self.assertRaises(runner.Rejected): runner.validate(*self.args[:4],rp,rh,'correctness')
    def test_duplicate_or_too_many_rejected(self):
        for probes in ([self.probe, self.probe], [dict(self.probe,id=str(i)) for i in range(9)]):
            self.manifest['probes'] = probes; self.refresh()
            with self.assertRaises(runner.Rejected): runner.validate(*self.args)
    def test_budget_and_horizon_rejected(self):
        for changes in ({'max_gpu_seconds':14401}, {'steps':30000}, {'scene':'heldout'}):
            self.manifest['probes'] = [dict(self.probe, **changes)]; self.refresh()
            with self.assertRaises(runner.Rejected): runner.validate(*self.args)

if __name__ == '__main__': unittest.main()
