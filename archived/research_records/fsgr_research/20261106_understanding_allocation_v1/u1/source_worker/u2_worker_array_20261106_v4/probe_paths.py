"""Bind correctness probes to separate outputs; no training or submission."""
import copy,re
from dataclasses import replace
from pathlib import Path

ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u2/correctness')
PROBE=re.compile(r'^U2-probe-[A-Za-z0-9][A-Za-z0-9_-]{0,47}$')

class ProbePathError(RuntimeError):pass

def bind_probe(candidate, probe, manifest, *, root=ROOT):
    """Derive probe config from a verified base candidate and frozen manifest.

    A task ID still identifies the experimental arm; a distinct probe ID owns
    its parent directory. Does not create directories or release execution.
    """
    if not isinstance(manifest,dict) or manifest.get('phase')!='U2' or manifest.get('mode')!='correctness':raise ProbePathError('correctness manifest required')
    probes=manifest.get('probes')
    if not isinstance(probes,list) or not 1<=len(probes)<=8:raise ProbePathError('invalid probe inventory')
    ids=[p.get('id') for p in probes if isinstance(p,dict)]
    if len(ids)!=len(probes) or len(set(ids))!=len(ids) or any(not isinstance(i,str) or not PROBE.fullmatch(i) for i in ids):raise ProbePathError('invalid or duplicate probe IDs')
    if not isinstance(probe,dict) or probe not in probes or probe.get('task_id')!=candidate.row.get('task_id'):raise ProbePathError('probe and base task do not match frozen manifest')
    task_id=candidate.row['task_id']; root=Path(root).resolve(); probe_root=(root/probe['id']).resolve(); out=(probe_root/task_id).resolve()
    if probe_root.parent!=root or out.parent!=probe_root:raise ProbePathError('invalid probe path')
    scientific=Path(candidate.row['output_dir']).resolve()
    if out==scientific or scientific in out.parents or out in scientific.parents:raise ProbePathError('probe and scientific output overlap')
    cfg=copy.deepcopy(candidate.config);cfg.output_dir=out/'training'
    row=dict(candidate.row,output_dir=str(out))
    return replace(candidate,row=row,config=cfg),{'probe_id':probe['id'],'task_id':task_id,'output_dir':str(out),'status':'NOT_RELEASED'}
