"""Run exactly the frozen probe assigned to this Slurm array element."""
import json,os,re
from correctness_release import TRUST_PATH,_read_pinned
from worker_skeleton import NotReleased
from run_probe import run_probe

def main():
    index=os.environ.get('SLURM_ARRAY_TASK_ID','')
    if not re.fullmatch(r'\d+',index):raise NotReleased('Slurm array task ID required')
    trust=json.loads(TRUST_PATH.read_text())
    manifest=_read_pinned(trust['manifest_path'],trust['manifest_sha256'])
    probes=manifest.get('probes')
    if manifest.get('phase')!='U2' or manifest.get('mode')!='correctness' or not isinstance(probes,list) or not 1<=len(probes)<=8:raise NotReleased('invalid frozen manifest')
    i=int(index)
    if i>=len(probes):raise NotReleased('array index outside frozen manifest')
    run_probe(probes[i]['id'])

if __name__=='__main__':main()
