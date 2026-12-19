import argparse,hashlib,json,os,sys
from pathlib import Path
R=Path(__file__).resolve().parent
B=R.parent
W=B/'user_override_20261107_v1/discovery_core44_v1/merged_candidate_v2'
sys.path.insert(0,str(W));import worker as w
from intervention import install
M=json.loads((R/'MATRIX.json').read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('train','eval'),required=True);p.add_argument('--index',type=int,required=True);a=p.parse_args()
 row=M['rows'][a.index]
 source=w.spec(row['source_core_row'])
 for k in ('capture','seed','arm','context'):
  if source[k]!=row[k]:raise RuntimeError('matrix source mismatch '+k)
 release=json.loads((W/'RELEASE.json').read_text())
 if release['worker_sha256']!=w.sha(W/'worker.py'):raise RuntimeError('frozen worker changed')
 locked=json.loads((W.parent/'prelaunch_freeze_v2/INPUT_LOCK.json').read_text())['scenes']['t04']['files']
 for path,digest in locked.items():
  if w.sha(path)!=digest:raise RuntimeError('input changed '+path)
 out=Path(row['output_dir']);out.parent.mkdir(parents=True,exist_ok=True)
 task=dict(source);task.update(task_id=row['task_id'],policy=row['policy'],output_dir=str(out))
 if a.stage=='train':
  out.mkdir(exist_ok=False)
  controls=B/'user_override_20261107_v1/controls_v2_historical_map';sys.path.insert(0,str(controls))
  with (out/'intervention_events.jsonl').open('x') as events:
   install(row['policy'],task,lambda rec:w.emit(events,rec))
   w.train(task,out,29999)
 else:
  if not (out/'training_receipt.json').is_file():raise RuntimeError('training receipt missing')
  w.evaluate(task,out,29999)
  receipt={'task':task,'evaluation':str(out/'evaluation_summary.json'),'status':'SCORED','job_id':os.environ.get('SLURM_JOB_ID')}
  w.write(out/'FIT_RECEIPT.json',receipt)
if __name__=='__main__':main()
