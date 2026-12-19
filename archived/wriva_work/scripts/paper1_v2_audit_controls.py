#!/usr/bin/env python3
"""Verify executed renderer controls and seed-matched Gaussian initialization."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='append',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import yaml
    by_renderer={};initialization={};rows=[]
    for run in args.run:
        preflight=json.loads((run/'preflight.json').read_text())
        complete=json.loads((run/'training_complete.json').read_text())
        config=yaml.load(Path(complete['config']).read_text(),Loader=yaml.Loader)
        parser=config.pipeline.datamanager.dataparser
        model=config.pipeline.model
        assert model.camera_optimizer.mode == 'off', f'{run}: camera optimization enabled'
        assert parser.orientation_method == 'none' and parser.center_method == 'none' and not parser.auto_scale_poses
        assert parser.downscale_factor == 1 and not parser.load_3D_points
        assert config.pipeline.datamanager.camera_res_scale_factor == 1.
        assert model.background_color == 'black'
        renderer=preflight['renderer']
        excluded={'_target','camera_optimizer'}
        # Each renderer's full model configuration is invariant across source,
        # budget and seed. Renderer-native differences remain intentional.
        controls={k:repr(v) for k,v in vars(model).items() if k not in excluded}
        if renderer in by_renderer:
            assert controls == by_renderer[renderer], f'{run}: renderer controls differ'
        else:
            by_renderer[renderer]=controls
        if renderer == 'nerfacto':
            assert not model.enable_collider
            environment=json.loads((run/'environment.json').read_text())
            assert environment.get('nerf_implementation') == model.implementation, f'{run}: requested/effective backend missing or differs'
            if model.implementation == 'tcnn':
                backend=json.loads((run/'runtime_backend.json').read_text())
                assert 'field.mlp_base.model' in backend['native_modules'], f'{run}: field silently fell back'
                assert environment.get('tcnn_build'), f'{run}: native dependency build not recorded'
                assert environment['packages'].get('tinycudann'), f'{run}: native package unavailable'
        else:
            assert model.random_init and model.num_random == 50000 and model.random_scale == 3.
            initial=json.loads((run/'initialization.json').read_text())
            assert initial['mode'] == 'explicit_random' and initial['count'] == 50000
            assert not initial['seed_points_available']
            key=preflight['seed']
            if key in initialization:
                assert initial['parameters_sha256'] == initialization[key], f'{run}: seed-matched clouds differ'
            else:
                initialization[key]=initial['parameters_sha256']
        rows.append(dict(run=str(run),renderer=renderer,pose_source=preflight['pose_source'],
                         seed=preflight['seed'],training_seconds=complete['training_seconds'],
                         peak_gpu_memory_bytes=complete['peak_gpu_memory_bytes']))
    payload=dict(schema_version=2,passed=True,runs=rows,renderer_controls=by_renderer,
                 splat_initialization_by_seed=initialization)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(passed=True,runs=len(rows),output=str(args.output))))

if __name__=='__main__':
    main()
