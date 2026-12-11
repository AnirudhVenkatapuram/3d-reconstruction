from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
import row
import matrix


class FakeTrainer:
    def __init__(self):raise AssertionError('real init should be blocked')
    def setup(self):raise AssertionError('real setup should be blocked')


@dataclass
class FakeConfig:
    good:int
    bad:object


class FakeSerializer:
    @staticmethod
    def canonical(x):
        if x=='bad':raise ValueError('opaque test field')
        return x


class AuditTests(unittest.TestCase):
    def test_block_actual_init_setup_but_allow_paused_stub(self):
        observed=[]
        def benign(cap,seed,arm):
            class Paused(FakeTrainer):
                def setup(self):raise RuntimeError('NOT RELEASED')
            try:Paused.setup(None)
            except RuntimeError:observed.append('paused_stub')
            return 'config','class','verifier','receipt'
        result=row.construct_without_real_setup(benign,FakeTrainer,'t02',42,'C10')
        self.assertEqual(result[0],'config');self.assertEqual(observed,['paused_stub'])
        def bad_setup(*args):FakeTrainer.setup(None)
        def bad_init(*args):FakeTrainer()
        for fn in (bad_setup,bad_init):
            with self.assertRaisesRegex(RuntimeError,'REAL_TRAINER_INIT_OR_SETUP_FORBIDDEN'):
                row.construct_without_real_setup(fn,FakeTrainer,'t02',42,'C10')

    def test_partial_fields_preserve_exception_and_continue(self):
        events=[];result=row.serialize_partial(FakeConfig(1,'bad'),FakeSerializer,events.append)
        self.assertEqual(len(result),2);self.assertEqual(result[0]['status'],'PASS')
        self.assertEqual(result[1]['status'],'ERROR');self.assertIn('opaque test field',result[1]['traceback'])

    def test_exclusive_journal_persists_prior_events(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'row.jsonl'
            with path.open('x') as f:
                row.emit(f,{'event':'START'});row.emit(f,{'event':'ERROR','error':'fixture'})
            events=[json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual([x['event'] for x in events],['START','ERROR'])
            with self.assertRaises(FileExistsError):path.open('x')

    def test_matrix_preserves_all_rows_and_separate_partial_streams(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);spec=root/'spec.json';spec.write_text('{}');job=root/'job';job.mkdir();calls=[]
            def runner(cmd,**kwargs):
                calls.append(cmd);kwargs['stdout'].write('partial stdout');kwargs['stderr'].write('partial stderr')
                if len(calls)==1:return NS(returncode=1)
                if len(calls)==2:raise subprocess.TimeoutExpired(cmd,300)
                p=Path(cmd[cmd.index('--out')+1]);p.write_text(json.dumps({'event':'END','status':'PASS'})+'\n')
                return NS(returncode=0)
            self.assertFalse(matrix.collect(spec,job,{'CUDA_VISIBLE_DEVICES':''},runner=runner))
            events=[json.loads(x) for x in (job/'MATRIX_EVENTS.jsonl').read_text().splitlines()]
            ends=[x for x in events if x['event']=='ROW_END'];self.assertEqual(len(ends),24)
            self.assertEqual(ends[0]['returncode'],1);self.assertIn('TimeoutExpired',ends[1]['exception'])
            self.assertEqual(Path(ends[0]['stdout_path']).read_text(),'partial stdout')
            self.assertEqual(Path(ends[1]['stderr_path']).read_text(),'partial stderr')
            self.assertEqual(events[-1]['status'],'FAIL')
            with self.assertRaises(FileExistsError):matrix.collect(spec,job,{},runner=runner)


if __name__=='__main__':unittest.main()
