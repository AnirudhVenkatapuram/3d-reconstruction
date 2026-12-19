#!/usr/bin/env python3
"""Durable gate: native two-renderer integration must pass before full training."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import traceback


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke-root',type=Path,default=Path('/scratch/qzf7nj/wriva/paper1_v2/smoke'))
    p.add_argument('--job',default='21606516')
    p.add_argument('--source-dir',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--output',type=Path,default=Path('/scratch/qzf7nj/wriva/paper1_v2/smoke_verified.json'))
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        scripts={name:sha(args.source_dir/name) for name in ['paper1_v2_run.py','paper1_v2_evaluate.py','paper1_v2_dreamsim.py']}
        runs=[args.smoke_root/f'{args.job}_{r}' for r in ['nerfacto','splatfacto']]
        targets=[];rows=[]
        for renderer,run in zip(['nerfacto','splatfacto'],runs):
            preflight=json.loads((run/'preflight.json').read_text())
            complete=json.loads((run/'training_complete.json').read_text())
            metric_path=run/'evaluation'/'metrics_dreamsim.json'
            metrics=json.loads(metric_path.read_text())
            assert preflight['iterations']==100 and preflight['renderer']==renderer
            assert preflight['runner_sha256']==scripts['paper1_v2_run.py'],'Smoke used a different runner source'
            assert metrics['evaluator_sha256']==scripts['paper1_v2_evaluate.py'],'Smoke used a different evaluator source'
            assert metrics['dreamsim_source']['script_sha256']==scripts['paper1_v2_dreamsim.py'],'Smoke used a different DreamSim source'
            assert metrics['step']==99 and metrics['num_images']==10
            assert metrics['aggregate']['dreamsim_type']=='open_clip_vitb32'
            assert metrics['aggregate']['dreamsim_version']=='0.2.1'
            images={}
            for item in metrics['per_image']:
                stem=item['image_stem'];assert stem not in images
                for key in ['psnr','ssim','lpips','dreamsim']:
                    assert math.isfinite(float(item[key])),f'Nonfinite {key}'
                pairs=run/'evaluation'/'pairs'
                assert sha(pairs/f'gt_{stem}.png')==item['ground_truth_sha256']
                assert sha(pairs/f'pred_{stem}.png')==item['prediction_sha256']
                images[stem]=(item['source_sha256'],item['ground_truth_sha256'],item['width'],item['height'])
            assert len(images)==10
            targets.append(images)
            rows.append(dict(renderer=renderer,run=str(run),metrics=str(metric_path),metrics_sha256=sha(metric_path),
                             training_seconds=complete['training_seconds'],peak_gpu_memory_bytes=complete['peak_gpu_memory_bytes']))
        assert targets[0]==targets[1],'Renderers scored different target pixels'
        controls_path=args.output.with_name('smoke_controls_verified.json')
        subprocess.run([sys.executable,str(args.source_dir/'paper1_v2_audit_controls.py'),
                        '--run',str(runs[0]),'--run',str(runs[1]),'--output',str(controls_path)],check=True)
        payload=dict(status='verified',passed=True,smoke_job=args.job,source_sha256=scripts,runs=rows,
                     targets=targets[0],controls=str(controls_path),controls_sha256=sha(controls_path),
                     scope='Integration/metric/protocol smoke only; not paper results')
        args.output.write_text(json.dumps(payload,indent=2)+'\n')
        print(json.dumps(dict(status='verified',output=str(args.output))))
    except Exception as exc:
        failure=args.output.with_name('smoke_verification_failed.json')
        failure.write_text(json.dumps(dict(status='failed',smoke_job=args.job,error=repr(exc),traceback=traceback.format_exc()),indent=2)+'\n')
        print(f'Smoke verification failed; no full training authorized by this gate: {exc}',file=sys.stderr)
        raise

if __name__=='__main__':
    main()
