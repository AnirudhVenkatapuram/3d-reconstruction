import hashlib,json,subprocess,itertools
from pathlib import Path
R=Path(__file__).resolve().parent
core=json.loads((R/'CORE_MATRIX.json').read_text());extra=json.loads((R/'SECONDARY_MATRIX.json').read_text());cr=core['rows'];sr=extra['rows']
assert len(cr)==44 and len(sr)==52
assert len({r['task_id'] for r in cr+sr})==96
assert len({r['output_dir'] for r in cr+sr})==96
assert sum(r['context']=='off' for r in cr)==28 and sum(r['context']=='aligned' for r in cr)==16
assert sum(r['repeat']==1 for r in cr)==4 and all(r['seed']==42 and r['context']=='off' and r['arm'] in ('N','C00') for r in cr if r['repeat']==1)
assert all(r['repeat']==0 and r['arm'] in ('C00','C10','C11','CS') for r in cr if r['context']=='aligned')
assert all(Path(r['output_dir']).is_relative_to('/scratch/qzf7nj/wriva/fsgr_research/20261107_merged_discovery_core44_v1/results') for r in cr+sr)
for name,digest in core['control_sha256'].items():assert hashlib.sha256((Path(core['control_dir'])/name).read_bytes()).hexdigest()==digest
for wave,rows in [('core',cr),('secondary',sr)]:
 assert [r['index'] for r in rows]==list(range(len(rows)))
 p=subprocess.run(['/home/qzf7nj/.conda/envs/ns2/bin/python',str(R/'draft_worker.py'),'--wave',wave,'--index','0'],capture_output=True,text=True)
 assert p.returncode and 'DRAFT ONLY' in p.stderr
for f in ('draft_array.slurm','secondary_array.slurm','submit.sh'):subprocess.run(['bash','-n',str(R/f)],check=True)
print('PASS: 44 core, 52 secondary, scratch outputs, blocked worker, shell syntax; NOT a scientific runner')
