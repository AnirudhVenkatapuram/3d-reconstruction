"""Provenance and exact-view baseline guard before second-scene refinements."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--stage',required=True);p.add_argument('--variant',default='')
    args=p.parse_args()
    if args.stage!='audit':
        runpy.run_module('fsgr.research.pilot',run_name='__main__');return
    import numpy as np
    import torch
    from fsgr.research.pilot import setup,train_view,evaluate,save
    spec=json.loads((args.run_dir/'spec.json').read_text())
    for name,digest in spec['source_sha256'].items():
        assert hashlib.sha256((args.run_dir/'source'/name).read_bytes()).hexdigest()==digest,name
    pipeline,model,renderer,checkpoint=setup(spec)
    assert Path(checkpoint).resolve()==Path(spec['checkpoint']).resolve()
    model.requires_grad_(False)
    dm=pipeline.datamanager
    assert len(dm.train_dataset)==spec['expected_train_count']
    original=json.loads(Path(spec['saved_dataparser_transform']).read_text())
    outputs=dm.train_dataparser_outputs
    transform_error=float(np.max(np.abs(outputs.dataparser_transform.cpu().numpy()-np.asarray(original['transform']))))
    scale_error=abs(float(outputs.dataparser_scale)-original['scale'])
    assert transform_error<=1e-6 and scale_error<=1e-8,(transform_error,scale_error)
    expected=json.loads((Path(spec['pack'])/'transforms.json').read_text())
    def stems(paths):return {Path(x).stem for x in paths}
    assert stems(dm.train_dataset.image_filenames)==stems(expected['train_filenames'])
    assert stems(dm.eval_dataset.image_filenames)==stems(expected['test_filenames'])
    assert stems(expected['val_filenames'])<=stems(dm.train_dataset.image_filenames)
    out=args.run_dir/'audit';out.mkdir(exist_ok=False)
    rows=[]
    with torch.no_grad():
        for i in spec['allocation_views']:
            camera,gt,stem=train_view(pipeline,i)
            error=float((model.get_outputs_for_camera(camera)['rgb']-renderer(camera)).abs().max())
            assert error<=5e-5,error
            rows.append({'stem':stem,'renderer_max_error':error})
    save(out/'audit.json',{'views':rows,'checkpoint':checkpoint,'gaussians':len(renderer.means),
        'dataparser_transform_max_error':transform_error,'dataparser_scale_error':scale_error,
        'pack':spec['pack'],'train_count':len(dm.train_dataset),'test_count':len(dm.eval_dataset),
        'data_sha256':hashlib.sha256((Path(spec['pack'])/'transforms.json').read_bytes()).hexdigest()})
    for split in ['val','test']:
        result=evaluate(pipeline,model,renderer,None,out,spec,split)
        assert result['num_images']==spec['expected_'+split+'_count']
    save(out/'complete.json',{'complete':True,'validation_for_selection':True,'test_reporting_only':True})

if __name__=='__main__':main()
