"""Only entered after the parent's approved Slurm and budget checks."""
import argparse
import probe

parser = argparse.ArgumentParser()
for name in ('receipt', 'spec', 'provider', 'output'): parser.add_argument('--' + name, required=True)
args = parser.parse_args()
probe.run_one_step(receipt_path=args.receipt, spec_path=args.spec,
                   provider_path=args.provider, output_dir=args.output)
