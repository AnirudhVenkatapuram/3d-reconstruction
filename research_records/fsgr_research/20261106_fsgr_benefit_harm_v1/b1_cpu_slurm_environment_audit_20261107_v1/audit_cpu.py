"""Read-only scheduler/cgroup audit plus own-process SIGTERM simulation.

Runs only inside a non-GPU ml_at_uva CPU Slurm allocation. Never submits or
cancels jobs and never imports torch. Final sacct is collected separately after
the allocation ends; this script records only the running-job view.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def write_once(path, value):
    path = Path(path)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(value, f, sort_keys=True, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    fd = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def command(args):
    try:
        p = subprocess.run(args, text=True, capture_output=True, timeout=20, check=False)
        return {'argv': args, 'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    except Exception as exc:
        return {'argv': args, 'exception': repr(exc)}


def slurm_fields(line):
    result = {}
    for token in line.strip().split():
        if '=' in token:
            key, value = token.split('=', 1)
            if key in result: raise RuntimeError('duplicate Slurm field: ' + key)
            result[key] = value
    return result


def assert_cpu_job(fields, job_id):
    if fields.get('JobId') != job_id or fields.get('JobState') != 'RUNNING':
        raise RuntimeError('job identity or running state mismatch')
    if fields.get('Account') != 'ml_at_uva' or fields.get('Partition') not in ('standard', 'standard-rivanna'):
        raise RuntimeError('audit must use the ml_at_uva standard CPU partition')
    tres = fields.get('AllocTRES', '')
    if not tres or re.search(r'(?:^|,)gres/gpu(?::[^=,]+)?=', tres):
        raise RuntimeError('CPU audit refuses any allocated GPU')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CUDA must be explicitly hidden')


def proc_info(pid):
    base = Path('/proc') / str(pid)
    try:
        stat = (base / 'stat').read_text()
        tail = stat[stat.rfind(')') + 2:].split()
        return {'pid': pid, 'state': tail[0], 'ppid': int(tail[1]), 'pgrp': int(tail[2]),
                'cgroup': (base / 'cgroup').read_text()}
    except (FileNotFoundError, ProcessLookupError):
        return {'pid': pid, 'state': 'ABSENT'}


def local_simulation(out):
    sim = Path(out) / 'local_sigterm'; sim.mkdir(mode=0o700)
    parent_script = ROOT / 'sim_parent.py'
    with (sim / 'parent.stdout').open('xb') as stdout, (sim / 'parent.stderr').open('xb') as stderr:
        parent = subprocess.Popen([sys.executable, str(parent_script), str(sim)],
                                  stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
        child_pid = None
        report = {'kind': 'LOCAL_OWN_PROCESS_PARENT_SIGTERM_ONLY',
                  'slurm_preemption_test': False, 'parent_pid': parent.pid}
        try:
            limit = time.monotonic() + 10
            while time.monotonic() < limit:
                if (sim / 'child.json').exists() and (sim / 'WATCHDOG_STARTED.json').exists(): break
                if parent.poll() is not None: raise RuntimeError('simulation parent exited before child started')
                time.sleep(.05)
            else: raise RuntimeError('simulation did not start within 10 seconds')
            child = json.loads((sim / 'child.json').read_text())
            child_pid = child['pid']
            if type(child_pid) is not int or child['ppid'] != parent.pid or child['pgrp'] != child_pid:
                raise RuntimeError('simulation child identity does not match its own parent/group')
            report['child_report'] = child
            report['child_before'] = proc_info(child_pid)
            report['parent_before'] = proc_info(parent.pid)
            # Terminate only the direct parent started by this audit; never scancel.
            parent.send_signal(signal.SIGTERM)
            report['parent_returncode'] = parent.wait(timeout=5)
            limit = time.monotonic() + 5
            states = []
            while time.monotonic() < limit:
                observed = proc_info(child_pid); states.append(observed)
                if observed['state'] in ('ABSENT', 'Z', 'X', 'x'): break
                time.sleep(.05)
            report['child_after_samples'] = states
            report['parent_kill_observation'] = 'DIRECT_CHILD_EXITED_OR_ZOMBIE' if states[-1]['state'] in ('ABSENT', 'Z', 'X', 'x') else 'DIRECT_CHILD_STILL_LIVE'
        except BaseException as exc:
            report.update(error=repr(exc), traceback=traceback.format_exc())
        finally:
            if parent.poll() is None:
                parent.kill(); parent.wait(timeout=5)
            # If our direct child survived, kill only its validated separate
            # process group. The child script itself has no descendants.
            if child_pid is not None:
                live = proc_info(child_pid)
                if live['state'] not in ('ABSENT', 'Z', 'X', 'x'):
                    if live.get('pgrp') != child_pid:
                        report['cleanup_error'] = 'refused to signal unexpected process group'
                    else:
                        try: os.killpg(child_pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                        report['cleanup_sent'] = 'SIGKILL_TO_OWN_VALIDATED_CHILD_GROUP'
                        until = time.monotonic() + 3
                        while time.monotonic() < until and proc_info(child_pid)['state'] not in ('ABSENT', 'Z', 'X', 'x'):
                            time.sleep(.05)
                        report['cleanup_final'] = proc_info(child_pid)
                        if report['cleanup_final']['state'] not in ('ABSENT', 'Z', 'X', 'x'):
                            report['cleanup_error'] = 'validated child still live after SIGKILL'
            stdout.flush(); os.fsync(stdout.fileno()); stderr.flush(); os.fsync(stderr.fileno())
    write_once(sim / 'SIMULATION_RESULT.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    jid = os.environ.get('SLURM_JOB_ID', '')
    if not re.fullmatch(r'\d+', jid): raise RuntimeError('Slurm job ID required')
    root = args.output_root.resolve(strict=True)
    out = root / ('cpu_audit_' + jid)
    out.mkdir(mode=0o700, exist_ok=False)
    write_once(out / 'STARTED.json', {'job_id': jid, 'phase': 'B1_CPU_SCHEDULER_AUDIT', 'gpu_used': False})
    result = {'job_id': jid, 'phase': 'B1_CPU_SCHEDULER_AUDIT', 'status': 'FAILED', 'gpu_used': False}
    try:
        ctrl = command(['scontrol', 'show', 'job', '-o', jid])
        result['scontrol'] = ctrl
        if ctrl.get('returncode') != 0: raise RuntimeError('scontrol job inspection failed')
        fields = slurm_fields(ctrl['stdout']); assert_cpu_job(fields, jid)
        result['scontrol_fields'] = fields
        result['squeue'] = command(['squeue', '-h', '-j', jid, '-o', '%i|%T|%P|%b|%j'])
        result['sacct_running'] = command(['sacct', '-X', '-P', '-n', '-j', jid,
            '--format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode'])
        keys = ('SLURM_JOB_ID', 'SLURM_JOB_ACCOUNT', 'SLURM_JOB_PARTITION', 'SLURM_ARRAY_JOB_ID',
                'SLURM_ARRAY_TASK_ID', 'SLURM_JOB_GPUS', 'SLURM_STEP_GPUS', 'CUDA_VISIBLE_DEVICES')
        result['environment'] = {key: os.environ.get(key) for key in keys}
        result['self_cgroup'] = Path('/proc/self/cgroup').read_text()
        result['self_cgroup_namespace'] = os.readlink('/proc/self/ns/cgroup')
        result['cgroup_mounts'] = [line for line in Path('/proc/self/mountinfo').read_text().splitlines()
                                   if ' - cgroup ' in line or ' - cgroup2 ' in line]
        result['self_status_fields'] = [line for line in Path('/proc/self/status').read_text().splitlines()
            if line.startswith(('NSpid:', 'SigBlk:', 'SigIgn:', 'SigCgt:', 'Seccomp:'))]
        result['source_sha256'] = {p.name: sha(p) for p in (ROOT/'audit_cpu.py', ROOT/'watchdog.py', ROOT/'sim_parent.py', ROOT/'sim_child.py')}
        result['simulation'] = local_simulation(out)
        result['status'] = 'OBSERVED_NEEDS_CPU_AUDIT'
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write_once(out / 'RUNNING_OBSERVATION.json', result)


if __name__ == '__main__': main()
