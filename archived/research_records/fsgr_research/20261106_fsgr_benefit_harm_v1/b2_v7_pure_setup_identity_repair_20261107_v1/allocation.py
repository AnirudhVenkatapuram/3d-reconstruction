"""Prospective correctness-allocation controls; no job submission.

No master receipt exists. This is a candidate and its approval pin is unset.
The Slurm array, full project registry and resource budget must be audited by a
master CPU release. Per-task runtime checks cannot make unregistered jobs obey.
"""
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import traceback
import uuid
import launch_authority

GPU_CAP_SECONDS = 52 * 3600
FIT_CAP_SECONDS = 48 * 3600
CORRECTNESS_CAP_SECONDS = 4 * 3600
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY',
            'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def seconds(value):
    """Parse Slurm D-HH:MM:SS, HH:MM:SS or MM:SS; reject unlimited."""
    if not isinstance(value, str) or not re.fullmatch(r'(?:(\d+)-)?\d{1,2}:\d{2}(?::\d{2})?', value):
        raise ValueError('invalid bounded Slurm duration')
    parts = value.split('-')
    days, clock = (int(parts[0]), parts[1]) if len(parts) == 2 else (0, parts[0])
    numbers = [int(x) for x in clock.split(':')]
    if len(numbers) == 2: numbers.insert(0, 0)
    h, m, s = numbers
    if m >= 60 or s >= 60 or (days and h >= 24): raise ValueError('invalid Slurm duration fields')
    return days * 86400 + h * 3600 + m * 60 + s


def fields(line):
    result = {}
    for token in line.strip().split():
        if '=' not in token: continue
        key, value = token.split('=', 1)
        if key in result: raise ValueError('duplicate scontrol field: ' + key)
        result[key] = value
    return result


def gpu_count(tres):
    pairs = {}
    for item in tres.split(','):
        if '=' not in item: continue
        key, value = item.split('=', 1)
        if key in pairs: raise ValueError('duplicate TRES')
        pairs[key] = value
    if 'gres/gpu' in pairs:
        count = int(pairs['gres/gpu'])
        typed = [int(v) for k, v in pairs.items() if k.startswith('gres/gpu:')]
        if typed and sum(typed) != count: raise ValueError('typed GPU count differs from total')
        return count
    typed = [int(v) for k, v in pairs.items() if k.startswith('gres/gpu:')]
    if not typed: raise ValueError('allocated GPU count absent')
    return sum(typed)


def validate_job(job, *, job_id, partition, reserved_seconds, min_remaining_seconds, shutdown_margin_seconds):
    if job.get('JobId') != job_id or job.get('JobState') != 'RUNNING':
        raise RuntimeError('Slurm job identity/state differs')
    if job.get('Account') != 'ml_at_uva' or job.get('Partition') != partition:
        raise RuntimeError('incorrect Slurm account or partition')
    if gpu_count(job.get('AllocTRES', '')) != 1:
        raise RuntimeError('exactly one allocated GPU required')
    if job.get('Restarts') != '0':
        raise RuntimeError('requeued allocation requires a new accounting audit')
    if any(type(x) is not int or x <= 0 for x in (reserved_seconds, min_remaining_seconds, shutdown_margin_seconds)):
        raise RuntimeError('invalid reservation or shutdown margin')
    limit = seconds(job.get('TimeLimit'))
    elapsed = seconds(job.get('RunTime'))
    if limit <= 0 or limit > reserved_seconds:
        raise RuntimeError('Slurm allocation time exceeds frozen reservation')
    remaining = limit - elapsed - shutdown_margin_seconds
    if remaining < min_remaining_seconds:
        raise RuntimeError('too little allocation time remains')
    return {'allocated_limit_seconds': limit, 'elapsed_allocation_seconds': elapsed,
            'safe_remaining_seconds': remaining, 'allocated_gpus': 1}


def validate_budget(manifest, task_id):
    if manifest.get('phase') != 'B2' or manifest.get('cap_gpu_seconds') != GPU_CAP_SECONDS:
        raise RuntimeError('wrong B2 phase cap')
    charged = manifest.get('charged_gpu_seconds')
    fit_charged = manifest.get('fit_charged_gpu_seconds')
    rows = manifest.get('tasks')
    if (type(charged) is not int or type(fit_charged) is not int or
        not 0 <= fit_charged <= charged or charged - fit_charged > CORRECTNESS_CAP_SECONDS or
        not isinstance(rows, list) or not rows or len(rows) > 48):
        raise RuntimeError('invalid spent budget or task list')
    seen, reserved = set(), 0
    for row in rows:
        tid, allot = row.get('task_id'), row.get('max_allocation_seconds')
        if not isinstance(tid, str) or tid in seen or type(allot) is not int or not 0 < allot <= 3600:
            raise RuntimeError('invalid or duplicate budget row')
        seen.add(tid); reserved += allot
    if task_id not in seen or charged + reserved > GPU_CAP_SECONDS or fit_charged + reserved > FIT_CAP_SECONDS:
        raise RuntimeError('task absent or B2/fit aggregate budget exceeded')
    return next(r['max_allocation_seconds'] for r in rows if r['task_id'] == task_id)


def _sync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def write_once(path, value):
    path = Path(path)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(value, f, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    _sync_dir(path.parent)


def reserve_slot(root, *, job_id, task_id, registry_sha):
    """Atomic cooperating lease. Never removed by the running GPU process."""
    root = Path(root)
    if not root.is_absolute() or not root.is_dir(): raise RuntimeError('existing absolute slot root required')
    if not re.fullmatch(r'\d+', job_id) or not task_id: raise ValueError('invalid slot owner')
    for index in range(2):
        slot = root / f'slot{index}'
        try: slot.mkdir(mode=0o700)
        except FileExistsError: continue
        _sync_dir(root)
        owner = {'job_id': job_id, 'task_id': task_id, 'registry_sha256': registry_sha,
                 'token': uuid.uuid4().hex, 'status': 'HELD_UNTIL_TERMINAL_AUDIT'}
        write_once(slot / 'OWNER.json', owner)
        return slot, owner
    raise RuntimeError('both cooperative project GPU slots are held')


def release_terminal(slot, *, expected_owner, audit_root):
    """Master CPU audit only: refuse absent, active or ambiguous sacct data."""
    slot = Path(slot)
    owner = json.loads((slot / 'OWNER.json').read_text())
    if owner != expected_owner: raise RuntimeError('slot owner changed')
    if command(['squeue', '-h', '-j', owner['job_id'], '-o', '%i|%T']).strip():
        raise RuntimeError('job remains in live scheduler inventory')
    accounting_output = command(['sacct', '-X', '-P', '-n', '-j', owner['job_id'], '--format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode'])
    records = [line.rstrip('|').split('|') for line in accounting_output.splitlines() if line.strip()]
    matches = [x for x in records if len(x) == 5 and x[0] == owner['job_id']]
    if len(matches) != 1 or matches[0][1].split()[0].rstrip('+') not in TERMINAL:
        raise RuntimeError('unambiguous terminal sacct record is required')
    row = matches[0]
    if not row[2].isdigit() or gpu_count(row[3]) != 1 or not re.fullmatch(r'\d+:\d+', row[4]):
        raise RuntimeError('final elapsed, allocated GPU or exit code missing')
    audit = Path(audit_root)
    if not audit.is_absolute() or not audit.is_dir():
        raise RuntimeError('existing absolute CPU audit directory required')
    suffix = owner['job_id'] + '_' + owner['token']
    evidence = {'status': 'TERMINAL_ACCOUNTING_VERIFIED_SLOT_RELEASE_REQUESTED',
                'owner': owner, 'state': row[1], 'elapsed_seconds': int(row[2]),
                'allocated_tres': row[3], 'allocated_gpu_seconds': int(row[2]), 'exit_code': row[4]}
    write_once(audit / ('TERMINAL_' + suffix + '.json'), evidence)
    (slot / 'OWNER.json').unlink()
    slot.rmdir()
    _sync_dir(slot.parent)
    write_once(audit / ('RELEASED_' + suffix + '.json'), dict(evidence, status='SLOT_RELEASED_AFTER_TERMINAL_ACCOUNTING'))
    return evidence


class DeadlineExceeded(RuntimeError): pass


@contextmanager
def deadline(remaining_seconds):
    if type(remaining_seconds) is not int or remaining_seconds <= 0:
        raise ValueError('positive integer deadline required')
    if signal.getitimer(signal.ITIMER_REAL)[0] != 0:
        raise RuntimeError('existing process timer; cannot enforce deadline')
    old = signal.getsignal(signal.SIGALRM)
    if old is None:
        raise RuntimeError('unrecognized inherited SIGALRM handler; cannot restore it safely')
    def alarm(signum, frame): raise DeadlineExceeded('allocation shutdown margin reached')
    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, remaining_seconds)
    try: yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def command(argv):
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=20).stdout


def authorize(receipt_path, spec_path, budget_path):
    if launch_authority.MASTER_RELEASE_RECEIPT_SHA256 is None:
        raise RuntimeError('NOT RELEASED: no master CPU release pinned')
    if sha(receipt_path) != launch_authority.MASTER_RELEASE_RECEIPT_SHA256:
        raise RuntimeError('master receipt hash mismatch')
    receipt, spec, budget = (json.loads(Path(p).read_text()) for p in (receipt_path, spec_path, budget_path))
    if receipt.get('decision') != 'PASS_B2_CORRECTNESS_RELEASE_FIXED_ARRAY' or receipt.get('spec_sha256') != sha(spec_path):
        raise RuntimeError('incorrect approved phase/spec')
    if spec.get('budget_manifest_sha256') != sha(budget_path): raise RuntimeError('budget identity mismatch')
    if spec.get('envelope_sha256') != sha(__file__): raise RuntimeError('startup envelope source mismatch')
    if spec.get('phase') != 'B2' or spec.get('scientific_array_allowed') is not True:
        raise RuntimeError('fixed B2 scientific spec required')
    if receipt.get('project_inventory_complete') is not True or receipt.get('single_array_throttle') != 2:
        raise RuntimeError('master must attest complete global inventory and central array throttle 2')
    task_id = spec['task_id']
    allotted = validate_budget(budget, task_id)
    return receipt, spec, allotted


def validate_array(info, array_id):
    """Require Slurm itself to report throttle 2; fail if format is unknown."""
    if info.get('JobId') != array_id:
        raise RuntimeError('central array identity mismatch')
    throttle = info.get('ArrayTaskThrottle')
    if throttle is None:
        match = re.search(r'%(\d+)$', info.get('ArrayTaskId', ''))
        throttle = match.group(1) if match else None
    if throttle != '2':
        raise RuntimeError('cannot verify central Slurm array throttle 2')


def validate_terminal_inventory(registry, central_array_id, accounting_output):
    expected = set(registry['gpu_job_ids']) - {central_array_id}
    records = [line.rstrip('|').split('|') for line in accounting_output.splitlines() if line.strip()]
    seen = set()
    for record in records:
        if len(record) != 2:
            raise RuntimeError('unparseable project accounting record')
        jid, state = record
        base = jid.split('_', 1)[0]
        if base not in expected or state.split()[0].rstrip('+') not in TERMINAL:
            raise RuntimeError('other registered project GPU job is not terminal')
        seen.add(base)
    if seen != expected:
        raise RuntimeError('terminal project job accounting unavailable')


def claim_task(root, *, task_id, job_id):
    """One immutable claim per row; no GPU process clears or retries it."""
    root = Path(root)
    if not root.is_absolute() or not root.is_dir(): raise RuntimeError('existing absolute task claim root required')
    if not re.fullmatch(r'[A-Za-z0-9_]+', task_id) or not re.fullmatch(r'\d+', job_id):
        raise RuntimeError('invalid task claim identity')
    path = root / task_id
    path.mkdir(mode=0o700, exist_ok=False)
    _sync_dir(root)
    owner = {'task_id': task_id, 'job_id': job_id, 'status': 'CLAIMED_UNTIL_MASTER_AUDIT'}
    write_once(path / 'OWNER.json', owner)
    return path


def validate_registry(registry, *, central_array_id, job_id, array_task_id, squeue_output):
    if registry.get('project') != 'fsgr_benefit_harm' or registry.get('central_array_id') != central_array_id:
        raise RuntimeError('wrong project or central array in registry')
    ids = registry.get('gpu_job_ids')
    if not isinstance(ids, list) or len(set(ids)) != len(ids) or central_array_id not in ids:
        raise RuntimeError('invalid registered project GPU jobs')
    if any(not isinstance(x, str) or not re.fullmatch(r'\d+', x) for x in ids):
        raise RuntimeError('invalid registered project GPU id')
    current = central_array_id + '_' + array_task_id
    live = {}
    for line in squeue_output.splitlines():
        parts = line.split('|')
        if len(parts) != 2 or not re.fullmatch(r'\d+(?:_\d+)?', parts[0]):
            raise RuntimeError('squeue inventory unparseable; central allocation not released')
        jid, state = parts
        base = jid.split('_', 1)[0]
        if base in ids:
            if base != central_array_id:
                raise RuntimeError('other registered project GPU job still live: ' + jid)
            if '_' not in jid:
                raise RuntimeError('central array task is not expanded')
            if state not in {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED', 'RESIZING', 'SIGNALING', 'STAGE_OUT'}:
                raise RuntimeError('unknown Slurm state')
            live[jid] = state
    if live.get(current) != 'RUNNING':
        raise RuntimeError('this array task is not running in scheduler inventory')
    if sum(state in {'RUNNING', 'COMPLETING'} for state in live.values()) > 2:
        raise RuntimeError('more than two central array tasks active')
    return {'job_id': job_id, 'array_task': current, 'live_registered': live,
            'unregistered_jobs_controlled': False}


def guarded_start(*, receipt_path, spec_path, budget_path, registry_path, work):
    """Startup boundary; caller's work is never reached without master release.

    Invoke as the first application operation from a new Slurm task before
    importing torch, teacher, provider or probe. Slots stay held after exit until
    a separate master CPU audit confirms terminal accounting. A killed process
    can leave a STARTED receipt and held slot, both requiring audit.
    """
    receipt, spec, reserved = authorize(receipt_path, spec_path, budget_path)
    for key, actual in (('master_receipt_path', receipt_path), ('spec_path', spec_path),
                        ('budget_path', budget_path), ('registry_path', registry_path)):
        if Path(spec[key]).resolve() != Path(actual).resolve():
            raise RuntimeError('launcher path differs from frozen spec: ' + key)
    work_source = inspect.getsourcefile(work) if callable(work) else None
    if not work_source or Path(work_source).resolve() != Path(spec['work_source_path']).resolve() or sha(work_source) != spec['work_source_sha256']:
        raise RuntimeError('startup work function does not match frozen source')
    if sha(registry_path) != spec.get('project_registry_sha256'):
        raise RuntimeError('project registry digest mismatch')
    registry = json.loads(Path(registry_path).read_text())
    job_id = os.environ.get('SLURM_JOB_ID', '')
    array_id = os.environ.get('SLURM_ARRAY_JOB_ID', '')
    task_id = os.environ.get('SLURM_ARRAY_TASK_ID', '')
    if not all(re.fullmatch(r'\d+', x) for x in (job_id, array_id, task_id)):
        raise RuntimeError('one registered central Slurm array task is required')
    if array_id != receipt.get('central_array_id') or array_id != spec.get('central_array_id'):
        raise RuntimeError('central array identity not approved')
    if task_id != str(spec.get('array_task_id')):
        raise RuntimeError('array task does not match frozen row')
    root = Path(spec['startup_receipt_root'])
    if not root.is_absolute() or not root.is_dir():
        raise RuntimeError('existing absolute startup receipt root required')
    out = root / (job_id + '_' + task_id)
    out.mkdir(mode=0o700, exist_ok=False)
    _sync_dir(root)
    start = time.monotonic()
    write_once(out / 'STARTED.json', {'status': 'STARTED', 'job_id': job_id, 'array_job_id': array_id,
        'array_task_id': task_id, 'task_id': spec['task_id'], 'phase': 'B2',
        'spec_sha256': sha(spec_path), 'budget_sha256': sha(budget_path),
        'registry_sha256': sha(registry_path), 'scientific_array_allowed': True})
    slot = owner = None
    try:
        partition = spec['partition_exact']
        if partition not in ('gpu', 'gpu-rivanna'):
            raise RuntimeError('unapproved GPU partition identity')
        user = spec['slurm_user']
        if not isinstance(user, str) or not re.fullmatch(r'[a-zA-Z0-9_-]+', user):
            raise RuntimeError('invalid Slurm user')
        validate_array(fields(command(['scontrol', 'show', 'job', '-o', array_id])), array_id)
        inventory = validate_registry(registry, central_array_id=array_id, job_id=job_id,
            array_task_id=task_id, squeue_output=command(['squeue', '--array', '-h', '-u', user, '-o', '%i|%T']))
        previous = [jid for jid in registry['gpu_job_ids'] if jid != array_id]
        if previous:
            validate_terminal_inventory(registry, array_id, command(['sacct', '-X', '-P', '-n',
                '-j', ','.join(previous), '--format=JobIDRaw,State']))
        info = validate_job(fields(command(['scontrol', 'show', 'job', '-o', job_id])), job_id=job_id,
            partition=partition, reserved_seconds=reserved, min_remaining_seconds=spec['min_remaining_seconds'],
            shutdown_margin_seconds=spec['shutdown_margin_seconds'])
        slot, owner = reserve_slot(spec['gpu_lease_root'], job_id=job_id, task_id=spec['task_id'],
                                   registry_sha=sha(registry_path))
        claim = claim_task(spec['task_claim_root'], task_id=spec['task_id'], job_id=job_id)
        # Recheck after acquisition; other master-registered jobs are not allowed.
        inventory = validate_registry(registry, central_array_id=array_id, job_id=job_id,
            array_task_id=task_id, squeue_output=command(['squeue', '--array', '-h', '-u', user, '-o', '%i|%T']))
        query_started = time.monotonic()
        info = validate_job(fields(command(['scontrol', 'show', 'job', '-o', job_id])), job_id=job_id,
            partition=partition, reserved_seconds=reserved, min_remaining_seconds=spec['min_remaining_seconds'],
            shutdown_margin_seconds=spec['shutdown_margin_seconds'])
        deadline_monotonic = query_started + info['safe_remaining_seconds']
        write_once(out / 'ALLOCATED.json', {'status': 'RUNNING', 'allocation': info, 'inventory': inventory,
                                          'slot': str(slot), 'slot_owner': owner, 'task_claim': str(claim),
                                          'deadline_monotonic': deadline_monotonic})
        if deadline_monotonic - time.monotonic() <= spec['terminate_grace_seconds']:
            raise RuntimeError('startup and receipt work consumed the remaining deadline')
        result = work(spec, out, deadline_monotonic)
        write_once(out / 'FINISHED.json', {'status': 'PROCESS_FINISHED_NOT_FINAL_ACCOUNTING',
            'process_seconds': time.monotonic() - start, 'slot': str(slot), 'slurm_id': job_id})
        return result
    except BaseException as exc:
        write_once(out / 'FAILURE.json', {'status': 'PROCESS_FAILED_NOT_FINAL_ACCOUNTING',
            'error': repr(exc), 'traceback': traceback.format_exc(), 'process_seconds': time.monotonic() - start,
            'slot': None if slot is None else str(slot), 'slurm_id': job_id})
        raise
