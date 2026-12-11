"""Freeze and extract genuine, context-matched VGGT guide maps for t02 recreation.

No training or quality-based map selection. Actual camera-query attention and
late-feature magnitude come from the same frozen four-view aggregator pass.
Official pad preprocessing is inverted before maps enter image-coordinate ADC.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import shlex
import shutil
import subprocess
import sys
import time

PYTHON = '/home/qzf7nj/.conda/envs/ns2/bin/python'
BASE = Path('/scratch/qzf7nj/wriva/fsgr_research/20261028_wriva_original_components_v2')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n'); temporary.replace(path)


def context_membership(transforms):
    """Four fixed pose-spread anchors; target first plus first three distinct anchors."""
    train = set(transforms['train_filenames'])
    frames = sorted((f for f in transforms['frames'] if f['file_path'] in train), key=lambda f:f['file_path'])
    if len(frames) != len(train) or len(train) < 4:
        raise ValueError('Four-view contexts require at least four unique training frames')
    positions = [[f['transform_matrix'][i][3] for i in range(3)] for f in frames]
    diameter2 = max(sum((x-y)**2 for x,y in zip(a,b)) for a in positions for b in positions)
    def distance(i,j):
        translation = sum((x-y)**2 for x,y in zip(positions[i],positions[j])) / max(diameter2,1e-12)
        a,b = frames[i]['transform_matrix'],frames[j]['transform_matrix']
        rotation = sum((a[r][c]-b[r][c])**2 for r in range(3) for c in range(3))/8
        return translation + rotation
    selected = [0]
    for _ in range(3):
        remaining = [i for i in range(len(frames)) if i not in selected]
        selected.append(max(remaining,key=lambda i:(min(distance(i,j) for j in selected),-i)))
    anchors = [Path(frames[i]['file_path']).stem for i in selected]
    contexts = {Path(f['file_path']).stem:[Path(f['file_path']).stem]+[a for a in anchors if a!=Path(f['file_path']).stem][:3] for f in frames}
    assert all(len(v)==len(set(v))==4 and v[0]==k for k,v in contexts.items())
    return contexts,anchors


def prepare(repo, stage, protocol='reconstruction', capture='t02'):
    if stage.exists():raise RuntimeError('Preserve existing cache stage; choose a new version')
    if protocol not in {'reconstruction','heldout'}:raise ValueError('Unknown exposure protocol')
    if capture not in {'t02','t04'}:raise ValueError('Unknown canonical capture')
    spec = read(BASE/'cases'/protocol/'spec.json')
    pack = Path('/scratch/qzf7nj/wriva/paper1_v2/splits')/capture/protocol/'100'
    transforms = read(pack/'transforms.json')
    targets=set(transforms['val_filenames']+transforms['test_filenames'])
    training=set(transforms['train_filenames'])
    observed=protocol=='reconstruction'
    if observed and not targets<=training:
        raise RuntimeError('All validation/reporting views must be intentionally observed')
    if not observed and targets & training:
        raise RuntimeError('Held-out target RGB must be absent from teacher and student training')
    required=(100 if observed else 85) if capture=='t02' else (300 if observed else 255)
    if len(training)!=required:raise RuntimeError('Unexpected canonical training count')
    contexts,anchors = context_membership(transforms)
    stage.mkdir(parents=True); stage=stage.resolve(); source=stage/'source'
    shutil.copytree(repo/'fsgr/fsgr',source/'python/fsgr',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(Path('/scratch/qzf7nj/vggt/vggt'),source/'python/vggt',ignore=shutil.ignore_patterns('__pycache__'))
    (source/'scripts').mkdir()
    shutil.copy2(repo/'fsgr/scripts/prepare_global_attention_cache.py',source/'scripts/prepare_global_attention_cache.py')
    weights={str(p.resolve()):sha(p) for p in Path(spec['vggt_checkpoint']).rglob('*') if p.is_file()}
    if not weights:raise RuntimeError('Missing pinned pretrained teacher')
    inputs={name:sha(pack/name) for name in transforms['train_filenames']}
    sources={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()}
    plan=dict(tag=stage.name,stage=str(stage),pack=str(pack),transforms_sha256=sha(pack/'transforms.json'),
        training_stems=sorted(contexts),context_membership=contexts,anchors=anchors,
        context_definition='target first; first three distinct among four deterministic pose-FPS anchors; squared position/diameter + squared rotation Frobenius/8; first anchor earliest filename',
        checkpoint=spec['vggt_checkpoint'],checkpoint_sha256=weights,input_sha256=inputs,source_sha256=sources,
        image_size=518,patch_size=14,preprocessing='official VGGT load_and_preprocess_images mode=pad; BICUBIC; invert white padding; rank on valid image region only',
        guide_coordinate_size=[518,518],normalization='tie-aware pixel midranks after inverse-padding; average about0.5; tests ranking rather than raw attention confidence',
        precision='frozen FP32 weights; autocast bfloat16 forward; selected QK logits/softmax float32',
        original_layer_indices_retained=[0,23],global_block=-1,query_kind='camera',context_size=4,
        shifted_map='deterministic cyclic row/column shift of stored fp16 attention; preserves histogram and periodic local pattern',
        account='ml_at_uva',gpu='NVIDIA RTX A6000',reporting_test_scored=False,train_only=True,
        capture=capture,protocol=protocol,training_count=len(training),
        evaluation_images_intentionally_in_training=observed,independent_validation=not observed,
        camera_source='Fixed supplied WRIVA; teacher uses training RGB only')
    write(stage/'PLAN.json',plan)
    shell='#!/bin/bash\nset -euo pipefail\nmodule load gcc/11.4.0\nmodule load cuda/12.8.0\n'
    shell+='export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"\nexport PYTHONNOUSERSITE=1\nexport PYTHONDONTWRITEBYTECODE=1\nexport OMP_NUM_THREADS=4\nexport MKL_NUM_THREADS=4\nexport HF_HUB_OFFLINE=1\n'
    shell+='export PYTHONPATH='+shlex.quote(str(source/'python'))+'\n'
    shell+=shlex.join([PYTHON,str(source/'scripts/prepare_global_attention_cache.py'),'--run','--plan',str(stage/'PLAN.json')])+'\n'
    (stage/'extract.sh').write_text(shell)
    write(stage/'preparation.json',dict(plan_sha256=sha(stage/'PLAN.json'),batch_sha256=sha(stage/'extract.sh'),status='prepared'))
    return stage/'PLAN.json'


def extract(plan_path):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from fsgr.vggt_backbone import load_frozen_vggt
    from fsgr.research.global_attention import capture_global_attention
    from fsgr.research.guide_maps import percentile_map
    from fsgr.research.paired_state import state_digest,rng_state
    from vggt.utils.load_fn import load_and_preprocess_images
    plan=read(plan_path);stage=Path(plan['stage']);pack=Path(plan['pack']);started=time.monotonic()
    if sha(plan_path)!=read(stage/'preparation.json')['plan_sha256']:raise RuntimeError('Frozen cache plan changed')
    for name,digest in plan['source_sha256'].items():
        if sha(stage/'source'/name)!=digest:raise RuntimeError('Extractor source changed: '+name)
    for name,digest in plan['checkpoint_sha256'].items():
        if sha(name)!=digest:raise RuntimeError('Teacher checkpoint changed')
    for name,digest in plan['input_sha256'].items():
        if sha(pack/name)!=digest:raise RuntimeError('Training pixels changed')
    if sha(pack/'transforms.json')!=plan['transforms_sha256']:raise RuntimeError('Camera/split pack changed')
    gpu=torch.cuda.get_device_name()
    if gpu!='NVIDIA RTX A6000':raise RuntimeError('Expected matched A6000 extraction')
    model=load_frozen_vggt(plan['checkpoint'],device=torch.device('cuda'))
    model.aggregator.cached_layer_indices={0,23}
    frozen_before={k:(p.data_ptr(),p._version) for k,p in model.named_parameters()}
    transforms=read(pack/'transforms.json');paths={Path(f['file_path']).stem:pack/f['file_path'] for f in transforms['frames']}
    image_tensor=load_and_preprocess_images([str(paths[s]) for s in plan['training_stems']],mode='pad')
    loaded={s:image_tensor[i] for i,s in enumerate(plan['training_stems'])}
    cache_names=['magnitude','attention','shuffled_attention'];entries={k:[] for k in cache_names};rows=[];normalization={};shifts={}
    for name in cache_names:(stage/name).mkdir()
    (stage/'raw').mkdir();(stage/'previews').mkdir()
    previews={'image_000001','image_000020','image_000050','image_000055','image_000061','image_000076'}
    parity=None
    for number,stem in enumerate(plan['training_stems']):
        context=plan['context_membership'][stem]
        x=torch.stack([loaded[s] for s in context])[None].cuda()
        before_rng=state_digest(rng_state())
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            if number==0:reference,start_reference=model.aggregator(x)
            tokens,start,cap=capture_global_attention(model,x,layer=-1,query_kind='camera')
        if state_digest(rng_state())!=before_rng:raise RuntimeError('Frozen attention extraction changed RNG')
        if number==0:
            differences={str(i):float((reference[i].float()-tokens[i].float()).abs().max()) for i in [0,23]}
            if start!=start_reference or any(d!=0 for d in differences.values()):raise RuntimeError('Capture changed native teacher output: '+str(differences))
            parity=dict(passed=True,output_max_abs_difference=differences,rng_unchanged=True,teacher_frozen=not any(p.requires_grad for p in model.parameters()),context=context)
            write(stage/'GPU_PARITY.json',parity);del reference
        raw_attention=cap.raw_patch_weights[0,0].float()
        raw_magnitude=cap.semantic_features[0,0].float().norm(dim=-1)
        iw,ih=Image.open(paths[stem]).size
        if iw>=ih:nw,nh=518,round(ih*(518/iw)/14)*14
        else:nw,nh=round(iw*(518/ih)/14)*14,518
        left,top=(518-nw)//2,(518-nh)//2
        def align(raw):
            full=F.interpolate(raw[None,None],size=(518,518),mode='bilinear',align_corners=False)[0,0]
            valid=full[top:top+nh,left:left+nw]
            return percentile_map(valid,(518,518)).cpu().half().numpy()
        magnitude,attention=align(raw_magnitude),align(raw_attention)
        hash_value=int(hashlib.sha256(('attention-placement-v1:'+stem).encode()).hexdigest()[:16],16)
        shift=(129+hash_value%260,129+(hash_value//260)%260)
        shifted=np.roll(attention,shift=shift,axis=(0,1));shifts[stem]=list(shift)
        if not np.array_equal(np.sort(attention.ravel()),np.sort(shifted.ravel())):raise RuntimeError('Placement control changed map values')
        for name,values in [('magnitude',magnitude),('attention',attention),('shuffled_attention',shifted)]:
            np.savez_compressed(stage/name/(stem+'.npz'),saliency=values,image_h=np.int32(518),image_w=np.int32(518),patch_size=np.int32(14))
            entries[name].append(dict(stem=stem,npz=stem+'.npz',image_h=518,image_w=518,patch_size=14))
        np.savez_compressed(stage/'raw'/(stem+'.npz'),attention=raw_attention.cpu().numpy(),magnitude=raw_magnitude.cpu().numpy(),source_destination_mass=cap.source_destination_mass.cpu().numpy(),source_destination_patch_mass=cap.source_destination_patch_mass.cpu().numpy())
        normalized=raw_attention/raw_attention.sum().clamp_min(1e-30)
        entropy=float(-(normalized*normalized.clamp_min(1e-30).log()).sum()/math.log(normalized.numel()))
        normalization[stem]=dict(original_wh=[iw,ih],resized_wh=[nw,nh],pad_left_top=[left,top],valid_wh=[nw,nh],cache_wh=[518,518])
        row=dict(stem=stem,context=context,raw_attention_min=float(raw_attention.min()),raw_attention_max=float(raw_attention.max()),raw_attention_std=float(raw_attention.std(unbiased=False)),within_target_patch_entropy=entropy,
            attention_rank_mean=float(attention.astype('float32').mean()),magnitude_rank_mean=float(magnitude.astype('float32').mean()),shift=shift,diagnostics=cap.diagnostics)
        rows.append(row)
        if stem in previews:
            shutil.copy2(paths[stem],stage/'previews'/(stem+'_reference.png'))
            for label,values in [('attention',attention),('magnitude',magnitude),('shifted_attention',shifted)]:
                Image.fromarray((values.astype('float32')*255).round().clip(0,255).astype('uint8')).save(stage/'previews'/(stem+'_'+label+'.png'))
        del tokens,cap,x,raw_attention,raw_magnitude
        if (number+1)%10==0:print(json.dumps(dict(completed=number+1,total=len(plan['training_stems']),seconds=time.monotonic()-started)),flush=True)
    if frozen_before!={k:(p.data_ptr(),p._version) for k,p in model.named_parameters()}:raise RuntimeError('Frozen teacher parameters changed')
    maps={}
    for name in cache_names:
        cache=stage/name;write(cache/'index.json',dict(version='1',entries=entries[name]))
        provenance=dict(train_only=True,single_image_context=False,image_size=518,patch_size=14,
            transforms_sha256=plan['transforms_sha256'],input_sha256=plan['input_sha256'],
            cache_sha256={p.name:sha(p) for p in cache.iterdir() if p.is_file()},
            context_membership=plan['context_membership'],context_definition=plan['context_definition'],source_sha256=plan['source_sha256'],
            checkpoint_sha256=plan['checkpoint_sha256'],original_layer_indices_retained=[0,23],
            preprocessing=plan['preprocessing'],normalization=plan['normalization'],map_coordinate_transforms=normalization,
            map_kind={'magnitude':'same-pass late-feature L2 magnitude percentile','attention':'true last-global-block camera-to-patch attention percentile','shuffled_attention':'cyclic_shifted_global_attention'}[name],
            cyclic_shifts=shifts if name=='shuffled_attention' else {},raw_attention_preserved=str(stage/'raw'),
            raw_diagnostics=str(stage/'DIAGNOSTICS.json'),precision=plan['precision'],
            saliency_only=True,perceptual_tokens_available=False,
            capture=plan.get('capture','t02'),protocol=plan.get('protocol','reconstruction'),
            evaluation_images_intentionally_in_training=plan['evaluation_images_intentionally_in_training'])
        write(cache/'provenance.json',provenance);maps[name]=dict(path=str(cache),provenance_sha256=sha(cache/'provenance.json'))
    write(stage/'DIAGNOSTICS.json',dict(rows=rows,gpu=gpu,seconds=time.monotonic()-started,gpu_parity=parity,teacher_parameter_versions_unchanged=True))
    write(stage/'cache_manifest.json',dict(version=1,pack=plan['pack'],training_stems=plan['training_stems'],transforms_sha256=plan['transforms_sha256'],maps=maps,
        extraction_definition=dict(layer=-1,query='camera_only',heads='mean',source_query_views='all four',key_softmax='all keys incl special',context_size=4),
        context_membership=plan['context_membership'],preprocessing=plan['preprocessing'],normalization=plan['normalization'],gpu_parity_sha256=sha(stage/'GPU_PARITY.json'),
        diagnostics_sha256=sha(stage/'DIAGNOSTICS.json'),raw_sha256={p.name:sha(p) for p in (stage/'raw').iterdir()},
        capture=plan.get('capture','t02'),protocol=plan.get('protocol','reconstruction'),
        train_only=True,evaluation_images_intentionally_in_training=plan['evaluation_images_intentionally_in_training'],reporting_test_scored=False))
    print('COMPLETE '+str(stage/'cache_manifest.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--submit',action='store_true');ap.add_argument('--run',action='store_true')
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);ap.add_argument('--stage',type=Path);ap.add_argument('--plan',type=Path)
    ap.add_argument('--protocol',choices=['reconstruction','heldout'],default='reconstruction')
    ap.add_argument('--capture',choices=['t02','t04'],default='t02')
    args=ap.parse_args()
    if args.prepare:print(prepare(args.repo.resolve(),args.stage.resolve(),args.protocol,args.capture))
    elif args.submit:
        plan=read(args.plan);stage=Path(plan['stage']);receipt=read(stage/'preparation.json')
        if receipt.get('job'):raise RuntimeError('Cache extraction already submitted')
        if sha(args.plan)!=receipt['plan_sha256'] or sha(stage/'extract.sh')!=receipt['batch_sha256']:raise RuntimeError('Frozen extraction plan/script changed')
        (stage/'logs').mkdir()
        cmd=['sbatch','--parsable','-A','ml_at_uva','-p','gpu','--gres=gpu:a6000:1','--cpus-per-task=4','--mem=64G','--time=02:00:00','--job-name=fsgr_true_attention_cache','--output='+str(stage/'logs/extract_%j.out'),'--error='+str(stage/'logs/extract_%j.err'),str(stage/'extract.sh')]
        job=subprocess.check_output(cmd,text=True).strip();receipt.update(job=job,status='submitted',command=cmd);write(stage/'preparation.json',receipt);print(job)
    elif args.run:extract(args.plan)
    else:ap.error('Choose --prepare, --submit, or --run')
