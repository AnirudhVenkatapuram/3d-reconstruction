"""Read-only terminal sacct follow-up for the CPU audit; no job submission."""
import argparse
from pathlib import Path
import re
from audit_cpu import command, write_once

TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY',
            'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE'}


def audit(job_id):
    if not re.fullmatch(r'\d+', job_id): raise ValueError('numeric Slurm ID required')
    queue = command(['squeue', '-h', '-j', job_id, '-o', '%i|%T'])
    if queue.get('returncode') != 0 or queue.get('stdout', '').strip():
        raise RuntimeError('job still in squeue or scheduler query failed')
    acct = command(['sacct', '-X', '-P', '-n', '-j', job_id,
        '--format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode,Account,Partition'])
    if acct.get('returncode') != 0: raise RuntimeError('sacct query failed')
    rows = [line.rstrip('|').split('|') for line in acct['stdout'].splitlines() if line.strip()]
    matches = [r for r in rows if len(r) == 7 and r[0] == job_id]
    if len(matches) != 1: raise RuntimeError('terminal accounting is absent or ambiguous')
    row = matches[0]
    if row[1].split()[0].rstrip('+') not in TERMINAL or not row[2].isdigit():
        raise RuntimeError('accounting state or elapsed time is invalid')
    if re.search(r'(?:^|,)gres/gpu(?::[^=,]+)?=', row[3]) or row[5] != 'ml_at_uva':
        raise RuntimeError('not the expected CPU-only allocation/account')
    return {'status': 'TERMINAL_CPU_ACCOUNTING_OBSERVED', 'job_id': job_id,
            'job_state': row[1], 'elapsed_seconds': int(row[2]), 'alloc_tres': row[3],
            'exit_code': row[4], 'account': row[5], 'partition': row[6], 'squeue': queue, 'sacct': acct,
            'gpu_used': False, 'scope': 'CPU audit only; no GPU/A6000 or preemption evidence'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_once(args.output, audit(args.job_id))
