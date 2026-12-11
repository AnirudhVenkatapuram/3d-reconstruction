"""Linux parent-process deadline candidate; no Slurm submission or GPU import.

This helper is NOT a release gate. Call only from a frozen startup envelope
after master authorization. It does not alter the parent's signal handlers.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import threading
import time

PR_SET_PDEATHSIG = 1


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def durable_once(path, value):
    path = Path(path)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(value, f, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    dfd = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(dfd)
    finally: os.close(dfd)


def _linux_pdeathsig(parent_pid):
    """Called in forked child before exec; close parent-death race."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        os._exit(124)
    if os.getppid() != parent_pid:
        os._exit(125)


def _validate_file(path, expected_sha, *, executable=False):
    p = Path(path)
    if not p.is_absolute() or not p.is_file() or sha(p) != expected_sha:
        raise RuntimeError('child executable/source identity mismatch')
    if executable:
        mode = p.stat().st_mode
        if not os.access(p, os.X_OK) or mode & (stat.S_ISUID | stat.S_ISGID):
            raise RuntimeError('executable is not usable or is setuid/setgid')
    return str(p.resolve())


class ChildFailure(RuntimeError): pass
class ChildDeadline(RuntimeError): pass


def run(*, executable, executable_sha256, script, script_sha256, args,
        work_dir, receipt_dir, deadline_monotonic, terminate_grace_seconds):
    """Run a fixed child; kill its process group if its monotonic deadline ends.

    Child is placed in a new session and gets SIGKILL when parent dies via
    Linux PR_SET_PDEATHSIG. Descendants may not inherit that signal: Slurm's
    cgroup and terminal-accounting audit are still required. Timeout cleanup
    targets the child's process group; processes that detach can evade it.
    """
    if sys.platform != 'linux' or not Path('/proc/self').exists():
        raise RuntimeError('Linux /proc and PR_SET_PDEATHSIG are required')
    if threading.current_thread() is not threading.main_thread() or threading.active_count() != 1:
        raise RuntimeError('fork pre-exec requires a single-threaded parent')
    executable = _validate_file(executable, executable_sha256, executable=True)
    script = _validate_file(script, script_sha256)
    if not isinstance(args, list) or any(not isinstance(x, str) or '\0' in x for x in args):
        raise RuntimeError('invalid literal child arguments')
    if not isinstance(deadline_monotonic, (int, float)) or type(terminate_grace_seconds) is not int or terminate_grace_seconds <= 0:
        raise RuntimeError('positive integer child deadline and grace required')
    if deadline_monotonic - time.monotonic() <= terminate_grace_seconds:
        raise RuntimeError('allocation deadline is too close to start child')
    wd, out = Path(work_dir), Path(receipt_dir)
    if not wd.is_absolute() or not wd.is_dir() or not out.is_absolute() or not out.is_dir():
        raise RuntimeError('existing absolute work and receipt directories required')
    argv = [executable, script, *args]
    parent_pid = os.getpid()
    durable_once(out / 'WATCHDOG_PREPARED.json', {'status': 'PREPARED', 'parent_pid': parent_pid,
        'argv': argv, 'executable_sha256': executable_sha256, 'script_sha256': script_sha256,
        'deadline_monotonic': deadline_monotonic, 'terminate_grace_seconds': terminate_grace_seconds})
    start = time.monotonic()
    child = None
    try:
        with (out / 'child.stdout').open('xb') as stdout, (out / 'child.stderr').open('xb') as stderr:
            if deadline_monotonic - time.monotonic() <= terminate_grace_seconds:
                raise RuntimeError('pre-child work exhausted shutdown reserve')
            child = subprocess.Popen(argv, cwd=str(wd), stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                start_new_session=True, preexec_fn=lambda: _linux_pdeathsig(parent_pid), close_fds=True)
            durable_once(out / 'WATCHDOG_STARTED.json', {'status': 'STARTED', 'parent_pid': parent_pid,
                'child_pid': child.pid, 'child_pgid': child.pid})
            try:
                child_time = max(0., deadline_monotonic - time.monotonic() - terminate_grace_seconds)
                return_code = child.wait(timeout=child_time)
            except subprocess.TimeoutExpired:
                durable_once(out / 'WATCHDOG_TIMEOUT.json', {'status': 'TIMEOUT', 'child_pid': child.pid,
                    'process_seconds': time.monotonic() - start})
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                try: child.wait(timeout=terminate_grace_seconds)
                except subprocess.TimeoutExpired: pass
                # The leader may exit while other members ignore SIGTERM.
                try: os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                child.wait()
                raise ChildDeadline('child exceeded monotonic deadline')
            finally:
                stdout.flush(); os.fsync(stdout.fileno())
                stderr.flush(); os.fsync(stderr.fileno())
        durable_once(out / 'WATCHDOG_EXIT.json', {'status': 'CHILD_EXITED', 'child_pid': child.pid,
            'return_code': return_code, 'process_seconds': time.monotonic() - start})
        if return_code != 0: raise ChildFailure('child exited ' + str(return_code))
        try: os.killpg(child.pid, 0)
        except ProcessLookupError: pass
        else:
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            raise ChildFailure('child left a live process group')
        return return_code
    except BaseException as exc:
        # Covers Python exceptions; abrupt external parent death leaves PREPARED
        # or STARTED, which requires Slurm accounting and master investigation.
        if child is not None and child.poll() is None:
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            child.wait()
        durable_once(out / 'WATCHDOG_FAILURE.json', {'status': 'FAIL', 'error': repr(exc),
            'child_pid': None if child is None else child.pid, 'process_seconds': time.monotonic() - start})
        raise
