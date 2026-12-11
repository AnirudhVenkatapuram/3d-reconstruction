"""Prospective child; preflight failures are written to launcher's receipt directory."""
import argparse
import importlib.util
import sys
from pathlib import Path
import traceback
import durable
import release_gate
import checkpoint_policy
import heldout_eval
import layout
import child_authority
import canonical_config

def main():
    parser = argparse.ArgumentParser()
    for name in ('receipt', 'spec', 'provider', 'output', 'preflight-receipt'): parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    record = {'status':'FAIL', 'stage':'preflight'}
    try:
        spec, _ = release_gate.check(args.receipt, args.spec)
        root, _, _ = layout.validate(spec)
        if Path(args.output) != root: raise RuntimeError('task output mismatch')
        checkpoint_policy.preflight()
        heldout_eval.preflight()
        path = str(Path(args.provider).resolve())
        expected = Path(__file__).resolve().parent / ('provider_nz.py' if spec['arm'] in ('N','Z') else 'provider_c.py')
        if Path(path) != expected or spec['source_and_input_sha256'].get(path) != release_gate.sha256(path):
            raise RuntimeError('provider path or hash mismatch')
        if '_b2_provider' in sys.modules: raise RuntimeError('provider module name already in use')
        module_spec = importlib.util.spec_from_file_location('_b2_provider', path)
        provider = importlib.util.module_from_spec(module_spec)
        sys.modules['_b2_provider'] = provider
        try: module_spec.loader.exec_module(provider)
        except BaseException:
            del sys.modules['_b2_provider']
            raise
        record['status'] = 'PASSED_PENDING_PROVIDER_CONFIG_COMPARISON'
    except BaseException as exc:
        record.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        durable.write_once(args.preflight_receipt, record)
    import scientific_fit
    with child_authority.verified_child_context(args.receipt, args.spec), canonical_config.source_authority():
        return scientific_fit.recorded_run(spec, provider, args.output)

if __name__ == '__main__': main()
