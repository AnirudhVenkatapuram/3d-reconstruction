"""CPU-only local subprocess tests; no Slurm jobs or GPU."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import watchdog


def wait_for(path, timeout=5):
    end = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < end: time.sleep(.02)
    if not path.exists(): raise AssertionError('timed out waiting for ' + str(path))


def dead_or_zombie(pid):
    return proc_state(pid) in ('ABSENT', 'Z', 'X', 'x')


def proc_state(pid):
    status = Path('/proc') / str(pid) / 'stat'
    try:
        value = status.read_text()
        return value[value.rfind(')') + 2:].split()[0]
    except (FileNotFoundError, ProcessLookupError): return 'ABSENT'


class Tests(unittest.TestCase):
    def args(self, root, content, extra=None, seconds=3):
        script = root / 'child.py'; script.write_text(content)
        output = root / 'output'; output.mkdir()
        return dict(executable=sys.executable, executable_sha256=watchdog.sha(sys.executable),
            script=str(script), script_sha256=watchdog.sha(script), args=extra or [],
            work_dir=str(root), receipt_dir=str(output), deadline_monotonic=time.monotonic()+seconds+1, terminate_grace_seconds=1)

    def test_success_and_exclusive_records(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); kw = self.args(root, "print('ok')\n")
            self.assertEqual(watchdog.run(**kw), 0)
            self.assertEqual((root/'output/child.stdout').read_text(), 'ok\n')
            self.assertTrue((root/'output/WATCHDOG_PREPARED.json').exists())
            self.assertTrue((root/'output/WATCHDOG_STARTED.json').exists())
            self.assertTrue((root/'output/WATCHDOG_EXIT.json').exists())
            with self.assertRaises(FileExistsError): watchdog.run(**kw)

    def test_nonzero_exit_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); kw = self.args(root, 'raise SystemExit(7)\n')
            with self.assertRaises(watchdog.ChildFailure): watchdog.run(**kw)
            self.assertIn('"return_code": 7', (root/'output/WATCHDOG_EXIT.json').read_text())
            self.assertTrue((root/'output/WATCHDOG_FAILURE.json').exists())

    def test_timeout_kills_child_group_and_records(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            content = "import os,time,pathlib,sys\npathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\ntime.sleep(30)\n"
            kw = self.args(root, content, [str(root/'child.pid')], seconds=1)
            with self.assertRaises(watchdog.ChildDeadline): watchdog.run(**kw)
            pid = int((root/'child.pid').read_text())
            self.assertTrue(dead_or_zombie(pid))
            self.assertTrue((root/'output/WATCHDOG_TIMEOUT.json').exists())
            self.assertTrue((root/'output/WATCHDOG_FAILURE.json').exists())

    def test_parent_termination_kills_direct_child(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); pidfile = root/'child.pid'
            content = "import os,time,pathlib,sys\npathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\ntime.sleep(30)\n"
            kw = self.args(root, content, [str(pidfile)], seconds=20)
            # The child of this test is the separate watchdog parent.
            import json
            argfile = root/'args.json'; argfile.write_text(json.dumps(kw))
            parentfile = root/'parent.py'
            parentfile.write_text('import json,sys\nsys.path.insert(0,sys.argv[1])\nimport watchdog\nwatchdog.run(**json.load(open(sys.argv[2])))\n')
            parent = subprocess.Popen([sys.executable, str(parentfile), str(Path(watchdog.__file__).parent), str(argfile)])
            try:
                wait_for(pidfile)
                wait_for(root/'output/WATCHDOG_STARTED.json')
                pid = int(pidfile.read_text())
                parent.send_signal(signal.SIGTERM)
                parent.wait(timeout=5)
                end = time.monotonic() + 5
                while not dead_or_zombie(pid) and time.monotonic() < end: time.sleep(.02)
                self.assertTrue(dead_or_zombie(pid), 'direct child survived parent death')
                self.assertTrue((root/'output/WATCHDOG_STARTED.json').exists())
                self.assertFalse((root/'output/WATCHDOG_EXIT.json').exists())
            finally:
                if parent.poll() is None: parent.kill(); parent.wait()

    def test_timeout_kills_sigterm_ignoring_descendant(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); grandfile = root/'grand.pid'
            grand = "import os,signal,time,pathlib,sys; signal.signal(signal.SIGTERM,signal.SIG_IGN); pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)"
            content = "import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]])\ntime.sleep(30)\n"
            kw = self.args(root, content, [grand, str(grandfile)], seconds=1)
            with self.assertRaises(watchdog.ChildDeadline): watchdog.run(**kw)
            pid = int(grandfile.read_text())
            end = time.monotonic() + 5
            while not dead_or_zombie(pid) and time.monotonic() < end: time.sleep(.02)
            self.assertTrue(dead_or_zombie(pid), 'descendant survived timeout process-group cleanup')

    def test_parent_death_does_not_guarantee_grandchild_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); directfile = root/'child.pid'; grandfile = root/'grand.pid'
            grand = "import os,time,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)"
            content = "import os,subprocess,sys,time,pathlib\npathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\nsubprocess.Popen([sys.executable,'-c',sys.argv[2],sys.argv[3]])\ntime.sleep(30)\n"
            kw = self.args(root, content, [str(directfile), grand, str(grandfile)], seconds=20)
            import json
            argfile = root/'args.json'; argfile.write_text(json.dumps(kw))
            parentfile = root/'parent.py'
            parentfile.write_text('import json,sys\nsys.path.insert(0,sys.argv[1])\nimport watchdog\nwatchdog.run(**json.load(open(sys.argv[2])))\n')
            parent = subprocess.Popen([sys.executable, str(parentfile), str(Path(watchdog.__file__).parent), str(argfile)])
            direct = None
            try:
                wait_for(directfile); wait_for(grandfile); wait_for(root/'output/WATCHDOG_STARTED.json')
                direct, grand_pid = int(directfile.read_text()), int(grandfile.read_text())
                parent.send_signal(signal.SIGTERM); parent.wait(timeout=5)
                end = time.monotonic() + 5
                states = []
                while not dead_or_zombie(direct) and time.monotonic() < end:
                    states.append(proc_state(direct)); time.sleep(.02)
                final_state = proc_state(direct)
                print('parent-death direct states:', sorted(set(states)), 'final:', final_state, file=sys.stderr)
                self.assertTrue(dead_or_zombie(direct), 'direct states=' + repr(states) + ' final=' + final_state)
                self.assertFalse(dead_or_zombie(grand_pid), 'unexpected platform behavior; review orphan assumption')
            finally:
                if direct is not None:
                    try: os.killpg(direct, signal.SIGKILL)
                    except ProcessLookupError: pass
                if parent.poll() is None: parent.kill(); parent.wait()

    def test_source_mismatch_fails_before_start(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); kw = self.args(root, 'pass\n'); kw['script_sha256'] = '0'*64
            with self.assertRaisesRegex(RuntimeError, 'identity mismatch'): watchdog.run(**kw)
            self.assertEqual(list((root/'output').iterdir()), [])


if __name__ == '__main__': unittest.main()
