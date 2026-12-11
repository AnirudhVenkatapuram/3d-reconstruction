"""One real B2-constructor-as-B3 config check; CPU Slurm only, no jobs."""
import argparse
import json
import os
import driver

p=argparse.ArgumentParser()
p.add_argument('--capture',choices=('t02','t04'),required=True)
p.add_argument('--seed',type=int,choices=(42,43),required=True)
p.add_argument('--arm',choices=driver.ARMS,required=True)
p.add_argument('--context',choices=('aligned','shifted'),required=True)
a=p.parse_args()
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
    raise RuntimeError('a CPU Slurm allocation with CUDA explicitly hidden is required')
config,trainer,verifier,receipt=driver.prepare_config(a.capture,a.seed,a.arm,a.context)
if config._target is not trainer:raise RuntimeError('constructor target changed')
print(json.dumps(receipt,sort_keys=True))
