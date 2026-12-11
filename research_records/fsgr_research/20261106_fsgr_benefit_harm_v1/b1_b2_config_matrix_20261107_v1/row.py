"""Inspect one hard-blocked B2 TrainerConfig; no trainer is instantiated."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inspect_config(config, capture, seed, arm, expected):
    model = config.pipeline.model
    parser = config.pipeline.datamanager.dataparser
    target = getattr(model, '_target', None)
    target_name = getattr(target, '__module__', '') + '.' + getattr(target, '__name__', '')
    fields = {'model_target': target_name,
              'max_gaussians': getattr(model, 'max_gaussians', None),
              'densify_saliency_lambda': getattr(model, 'densify_saliency_lambda', None),
              'enable_perceptual_loss': getattr(model, 'enable_perceptual_loss', None),
              'beta': getattr(model, 'beta', None),
              'perceptual_target_source': getattr(model, 'perceptual_target_source', None),
              'perceptual_token_layer': getattr(model, 'perceptual_token_layer', None),
              'perceptual_render_size': getattr(model, 'perceptual_render_size', None),
              'perceptual_every_n_steps': getattr(model, 'perceptual_every_n_steps', None),
              'guidance_mode': getattr(model, 'guidance_mode', None),
              'reconstruction_objective': getattr(model, 'reconstruction_objective', None),
              'saliency_weighted_l1': getattr(model, 'saliency_weighted_l1', None),
              'feature_cache_dir': str(getattr(model, 'feature_cache_dir', None)),
              'vggt_checkpoint': str(getattr(model, 'vggt_checkpoint', None)),
              'training_pack': str(parser.data),
              'parser_downscale_factor': parser.downscale_factor,
              'use_absgrad': getattr(model, 'use_absgrad', None),
              'machine_seed': config.machine.seed,
              'max_num_iterations': config.max_num_iterations,
              'load_checkpoint': str(config.load_checkpoint)}
    problems = []
    def require(condition, message):
        if not condition: problems.append(message)
    require(target_name == expected['native_target' if arm == 'N' else 'wrapper_target'], 'model target differs')
    require(Path(parser.data).resolve() == Path(expected['captures'][capture]['pack']).resolve(), 'training pack differs')
    require(config.machine.seed == seed and config.max_num_iterations == 28999, 'seed or iteration count differs')
    require(parser.downscale_factor == 1 and fields['use_absgrad'] is True, 'downscale or native absgrad differs')
    if arm != 'N':
        require(fields['max_gaussians'] == 0, 'algorithmic max_gaussians must be zero')
        require(fields['densify_saliency_lambda'] == 0, 'map-off density lambda must be zero')
        require(fields['saliency_weighted_l1'] is False, 'saliency-weighted RGB must be off')
        require(fields['guidance_mode'] == 'activation', 'guidance mode differs')
        require(Path(fields['vggt_checkpoint']).resolve() == Path(expected['teacher_checkpoint']).resolve(), 'teacher checkpoint path differs')
        if arm == 'Z':
            require(fields['enable_perceptual_loss'] is False and fields['beta'] == 0, 'Z feature objective must be disabled')
            require(getattr(model, 'feature_cache_dir', None) is None, 'Z feature cache must be absent')
        else:
            for key, value in [('enable_perceptual_loss', True), ('beta', 1e-5),
                               ('perceptual_target_source', 'matched_gt'), ('perceptual_token_layer', -1),
                               ('perceptual_render_size', 518), ('perceptual_every_n_steps', 1)]:
                require(fields[key] == value, f'feature setting differs: {key}')
            require(Path(fields['feature_cache_dir']).resolve() == Path(expected['captures'][capture]['token_cache']).resolve(), 'feature cache path differs')
    if target is not None:
        target_source = Path(inspect.getfile(target))
        fields['target_source_path'] = str(target_source.resolve())
        fields['target_source_sha256'] = sha(target_source)
        expected_dir = expected['native_source_dir'] if arm == 'N' else expected['captures'][capture]['frozen_source_dir']
        require(target_source.resolve().is_relative_to(Path(expected_dir).resolve()), 'target source outside expected source tree')
        expected_hash = expected['native_source_sha256'] if arm == 'N' else expected['captures'][capture]['wrapper_source_sha256']
        require(fields['target_source_sha256'] == expected_hash, 'target source digest differs')
    return fields, problems


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--spec', required=True)
    p.add_argument('--capture', required=True, choices=['t02','t04'])
    p.add_argument('--seed', type=int, required=True, choices=[42,43])
    p.add_argument('--arm', required=True, choices=['N','Z','C00','C10','C01','C11'])
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CUDA_VISIBLE_DEVICES must be empty')
    spec = json.loads(Path(args.spec).read_text())
    source = Path(spec['constructor'])
    if sha(source) != spec['constructor_sha256']:
        raise RuntimeError('constructor source changed')
    sys.path.insert(0, str(source.parent))
    from prepare_b2 import prepare
    import torch
    if torch.cuda.is_available(): raise RuntimeError('CUDA unexpectedly available')
    config, trainer_cls, verifier, receipt = prepare(args.capture, args.seed, args.arm)
    fields, issues = inspect_config(config, args.capture, args.seed, args.arm, spec)
    # prepare() only tests hard-stopping methods; it does not create a trainer.
    if config._target is not trainer_cls or receipt.get('trainer_setup') is not False or receipt.get('restore_run') is not False or receipt.get('scientific_fit') is not False:
        issues.append('paused trainer identity or no-execution receipt mismatch')
    result = {'capture': args.capture, 'seed': args.seed, 'arm': args.arm,
              'status': 'PASS' if not issues else 'FAIL', 'issues': issues,
              'fields': fields, 'source_receipt': receipt,
              'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
              'trainer_setup': False, 'checkpoint_deserialization': False, 'training': False}
    print('B2_CONFIG_AUDIT_JSON=' + json.dumps(result, sort_keys=True))
    if issues: raise SystemExit(1)


if __name__ == '__main__': main()
