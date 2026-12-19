"""Blocked science entry: never initializes a trainer or GPU in this version."""
import argparse
import release_gate
import checkpoint_policy
import heldout_eval

def main():
    parser = argparse.ArgumentParser()
    for name in ('receipt', 'spec', 'provider', 'output'): parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    release_gate.check(args.receipt, args.spec)
    checkpoint_policy.preflight()
    heldout_eval.preflight()
    raise RuntimeError('BLOCKED: reviewed full-fit provider wiring is absent')

if __name__ == '__main__': main()
