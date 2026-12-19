"""Only entered after the parent's approved Slurm and budget checks."""
import argparse
import release_gate


def main():
    parser = argparse.ArgumentParser()
    for name in ('receipt', 'spec', 'provider', 'output'): parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    spec, _ = release_gate.check(args.receipt, args.spec)
    import source_guard
    source_guard.verify(spec, args.provider)
    import probe_nz
    probe_nz.run_one_step(receipt_path=args.receipt, spec_path=args.spec,
                       provider_path=args.provider, output_dir=args.output)


if __name__ == '__main__': main()
