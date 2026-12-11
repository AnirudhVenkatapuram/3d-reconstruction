"""Run pinned historical constructor worker with native trainer hard-blocked."""
import hashlib,os,runpy,sys
from pathlib import Path
if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('CPU Slurm only')
from nerfstudio.engine.trainer import Trainer
def prohibited(*args,**kwargs):raise RuntimeError('REAL_TRAINER_INIT_OR_SETUP_FORBIDDEN')
Trainer.__init__=prohibited;Trainer.setup=prohibited
worker=Path(__file__).resolve().parent.parent/'b2_scientific_runner_20261107_v4/legacy_config_worker.py'
if hashlib.sha256(worker.read_bytes()).hexdigest()!='d2e617be8db38c4989b1a0b73d3d235060ebb41c146b05e5465064f45aa68543':raise RuntimeError('legacy worker source mismatch')
sys.argv[0]=str(worker)
runpy.run_path(str(worker),run_name='__main__')
