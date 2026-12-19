"""Prospective Slurm process entrypoint; does not submit or release jobs.

The separately pinned `launch_authority.py` is the external master trust root.
This module deliberately imports no torch/CUDA, provider or probe in the parent.
"""
import argparse
from pathlib import Path
import allocation
import launch_authority
import watchdog


def launch_child(spec, receipt_dir, deadline_monotonic):
    pins = spec.get('source_and_input_sha256')
    watchdog_path = str(Path(watchdog.__file__).resolve())
    child_path = str(Path(spec['child_script']).resolve())
    authority_path = str(Path(launch_authority.__file__).resolve())
    if not isinstance(pins, dict) or authority_path in pins:
        raise RuntimeError('invalid source pins or circular launcher-authority pin')
    if pins.get(watchdog_path) != watchdog.sha(watchdog_path):
        raise RuntimeError('watchdog source is not frozen')
    if pins.get(child_path) != spec['child_script_sha256'] or watchdog.sha(child_path) != spec['child_script_sha256']:
        raise RuntimeError('child source is not frozen')
    return watchdog.run(executable=spec['python_executable'], executable_sha256=spec['python_executable_sha256'],
        script=spec['child_script'], script_sha256=spec['child_script_sha256'],
        args=['--receipt', spec['master_receipt_path'], '--spec', spec['spec_path'],
              '--provider', spec['provider_path'], '--output', spec['output_dir'],
              '--preflight-receipt', str(Path(receipt_dir) / 'child_preflight.json')],
        work_dir=spec['work_dir'], receipt_dir=str(receipt_dir),
        deadline_monotonic=deadline_monotonic, terminate_grace_seconds=spec['terminate_grace_seconds'])


def main():
    parser = argparse.ArgumentParser()
    for name in ('receipt', 'spec', 'budget', 'registry'): parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for module in (launch_authority, allocation, watchdog):
        if Path(module.__file__).resolve().parent != root:
            raise RuntimeError('launcher module loaded from outside unified snapshot')
    # The master must independently pin launcher, authority and Slurm script
    # in the CPU release receipt; this cannot self-authenticate the trust root.
    return allocation.guarded_start(receipt_path=args.receipt, spec_path=args.spec,
        budget_path=args.budget, registry_path=args.registry, work=launch_child)


if __name__ == '__main__': main()
