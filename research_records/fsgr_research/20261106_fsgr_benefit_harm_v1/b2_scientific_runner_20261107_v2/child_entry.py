"""Prospective scientific child: blocked before provider setup or GPU use."""
import argparse
import importlib.util
from pathlib import Path
import release_gate
import checkpoint_policy
import heldout_eval

def main():
    parser = argparse.ArgumentParser()
    for name in ('receipt', 'spec', 'provider', 'output'): parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    spec, _ = release_gate.check(args.receipt, args.spec)
    checkpoint_policy.preflight()
    heldout_eval.preflight()
    path = str(Path(args.provider).resolve())
    expected = Path(__file__).resolve().parent / ('provider_nz.py' if spec['arm'] in ('N','Z') else 'provider_c.py')
    if Path(path) != expected or spec['source_and_input_sha256'].get(path) != release_gate.sha256(path):
        raise RuntimeError('provider path or hash mismatch')
    module_spec = importlib.util.spec_from_file_location('_b2_provider', path)
    provider = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(provider)
    import scientific_fit
    return scientific_fit.recorded_run(spec, provider, args.output)

if __name__ == '__main__': main()
