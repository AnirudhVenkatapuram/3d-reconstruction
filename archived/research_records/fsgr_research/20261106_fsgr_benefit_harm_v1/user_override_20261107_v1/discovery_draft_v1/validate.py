import hashlib,itertools,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent;m=json.loads((R/'DRAFT_MATRIX.json').read_text());rows=m['rows']
expected=set(itertools.product(('t02','t04'),(42,43),(0,1),('off','aligned'),('N','Z','C00','C10','C11','CS')))
actual={(r['capture'],r['seed'],r['repeat'],r['context'],r['arm']) for r in rows}
assert len(rows)==96 and actual==expected and len({r['task_id'] for r in rows})==96 and len({r['output_dir'] for r in rows})==96
assert [r['index'] for r in rows]==list(range(96)) and all((r['start_step'],r['end_step'])==(1001,29999) for r in rows)
assert m['status']=='DRAFT_NOT_RELEASED' and m['concurrency']==2 and m['historical_map_strength']==.25
for name,digest in m['control_sha256'].items():assert hashlib.sha256((Path(m['control_dir'])/name).read_bytes()).hexdigest()==digest
subprocess.run(['bash','-n',str(R/'draft_array.slurm')],check=True);subprocess.run(['bash','-n',str(R/'submit.sh')],check=True)
p=subprocess.run(['/usr/bin/python3',str(R/'draft_worker.py'),'--index','0'],capture_output=True,text=True)
assert p.returncode!=0 and 'DRAFT ONLY' in p.stderr
print(json.dumps({'status':'PASS_DRAFT_STRUCTURE_NOT_TRAINING','rows':len(rows),'conditions':len(expected),'shell_syntax':'pass','fail_closed':'pass','actual_trainer_or_map_integration':'not implemented'}))
