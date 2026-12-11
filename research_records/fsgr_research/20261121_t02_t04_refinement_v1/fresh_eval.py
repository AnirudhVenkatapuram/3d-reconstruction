"""Fresh-process checkpoint evaluation; preserves initial same-process smoke scoring."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import run

def main():
    for name,digest in json.loads((ROOT/'FRESH_EVAL_LOCK.json').read_text())['files'].items():
        if run.w.sha(name)!=digest:raise RuntimeError('fresh evaluation source changed '+name)
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);a=p.parse_args()
    run.locked();spec=json.loads((ROOT/'SPEC.json').read_text());row=spec['rows'][a.index]
    original=Path(spec['output_root'])/'smoke'/row['task_id']
    out=Path(spec['output_root'])/'fresh_smoke_evaluation'/row['task_id']
    out.mkdir(parents=True,exist_ok=False)
    for name in ('step-000001100.ckpt','training_receipt.json'):
        (out/name).symlink_to(original/name)
    task=run.w.spec(row['source_core_row'])
    run.w.evaluate(task,out,1100)
    initial=json.loads((original/'evaluation_summary.json').read_text())
    fresh=json.loads((out/'evaluation_summary.json').read_text())
    diffs={k:fresh[k]-initial[k] for k in ('psnr','ssim','lpips','dreamsim_mean','worst_20_percent_dreamsim')}
    if any(abs(x)>1e-4 for x in diffs.values()):raise RuntimeError('fresh-process score mismatch '+str(diffs))
    run.w.write(out/'FRESH_EVALUATION_RECEIPT.json',{'status':'PASS_FRESH_PROCESS_EVALUATION',
        'row':row,'score_differences':diffs,'checkpoint_sha256':run.w.sha(out/'step-000001100.ckpt'),
        'job_id':os.environ.get('SLURM_JOB_ID')})

if __name__=='__main__':main()
