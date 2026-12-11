"""Discovery inputs as audited in CPU job 22555615; no trainer execution."""
import hashlib,json
from pathlib import Path

BASE=Path('/scratch/qzf7nj/wriva/fsgr_research')
RECEIPT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/teacher_provenance_v1/HASH_RESULTS.json')
RECEIPT_SHA='36690fd22f8a713f46b218a6a66fd0697bc730e40b62d4890afe97474aa09e40'
TEACHER=Path('/home/qzf7nj/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9')
TOKEN_RECEIPT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/token_cache_audit_v1/RESULTS.json')
TOKEN_SHA='392cef810ced69a63cf9070c081f5e5b9a02a99589326144a0315dabdcdf8c28'
TOKEN_PATHS={'t02':BASE/'20261027_wriva_saliency_heldout_v1/cache','t04':BASE/'20261027_wriva_rank_t04_heldout_v1/cache'}
EXPECTED={
 't02':{'plan':'d74e225e89eb6e47bee39ce361aa020b46733f2eb297e8ae4ee6cb24216d3dcd','manifest':'ef0faa75aeb70f53bfb0d136a5329dbc8cc47d42f47ee9af151dabaa005d8da1','provenance':'6d98b4aa770f682eb6822e98c44ef0ad228a346c1f56caeee4b5c1be00942594','train':85,'held':15},
 't04':{'plan':'8e767d2c7fef6ea981a2fe3920380c95427e24c57fd380ee5bc434d42cfdd21e','manifest':'433921a3b20e2c100a5133538eff3a242a60943e79b584bbf0e4e1ba8deddae8','provenance':'f6bf3cff3818c75d1d4cffdbdbef73df071686cc4e9046ba514a6695ee81ed34','train':255,'held':45},
}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())

def load_audited_sources(capture, *, receipt=RECEIPT, receipt_sha=RECEIPT_SHA):
    if capture not in EXPECTED: raise ValueError('unsupported discovery capture')
    if sha(receipt)!=receipt_sha: raise RuntimeError('audit receipt identity mismatch')
    result=read(receipt); expected=EXPECTED[capture]
    if result.get('job_id')!='22555615' or result.get('status')!='PASS': raise RuntimeError('teacher audit did not pass')
    checked=result.get(capture,{})
    if checked.get('mismatches')!=[] or checked.get('counts',{}).get('cache')!=expected['train']+1 or checked.get('counts',{}).get('train_rgb')!=expected['train']:
        raise RuntimeError('attention or RGB hash coverage incomplete')
    teacher=result.get('teacher',{})
    for fname in ('config.json','model.safetensors'):
        target=(TEACHER/fname).resolve(strict=True)
        item=teacher.get(str(target))
        if not item or item.get('actual')!=item.get('expected'): raise RuntimeError('teacher checkpoint identity unverified')
    base=BASE/f'20261028_{capture}_heldout_attention_cache_v1'
    files={'plan':base/'PLAN.json','manifest':base/'cache_manifest.json','provenance':base/'attention/provenance.json'}
    for k,p in files.items():
        if sha(p)!=expected[k]:raise RuntimeError('source metadata hash mismatch: '+k)
    plan=read(files['plan']); manifest=read(files['manifest']); provenance=read(files['provenance'])
    transforms=Path(plan['pack'])/'transforms.json'
    if sha(transforms)!=plan['transforms_sha256']: raise RuntimeError('training split identity mismatch')
    split=read(transforms); train={Path(p).stem for p in split['train_filenames']}; held={Path(p).stem for p in split['val_filenames']+split['test_filenames']}
    contexts=plan['context_membership']
    if len(train)!=expected['train'] or len(held)!=expected['held'] or train&held or set(contexts)!=train:
        raise RuntimeError('invalid fitting/heldout split')
    if contexts!=manifest['context_membership'] or contexts!=provenance['context_membership']:
        raise RuntimeError('teacher context disagreement')
    if not all(len(v)==4 and len(set(v))==4 and v[0]==k and set(v)<=train for k,v in contexts.items()):
        raise RuntimeError('teacher context includes non-fitting view or wrong target')
    if not plan['train_only'] or plan['evaluation_images_intentionally_in_training'] or not provenance['saliency_only'] or provenance['perceptual_tokens_available']:
        raise RuntimeError('attention exposure or cache type differs')
    if sha(TOKEN_RECEIPT)!=TOKEN_SHA: raise RuntimeError('token audit receipt identity mismatch')
    token=read(TOKEN_RECEIPT); checked_token=token.get(capture,{})
    if token.get('job_id')!='22555695' or token.get('status')!='PASS_ENUMERATED' or checked_token.get('problems')!=[]:
        raise RuntimeError('token cache audit failed')
    if checked_token.get('counts')!={'hash_records':expected['train']+1,'npz':expected['train']}:
        raise RuntimeError('token cache audit coverage incomplete')
    wanted_headers={f'tokens.npy:(1369, 2048):float16:fortran=False':expected['train'],f'saliency.npy:(518, 518):float16:fortran=False':expected['train']}
    if checked_token.get('headers')!=wanted_headers: raise RuntimeError('token schema mismatch')
    token_dir=TOKEN_PATHS[capture]
    if sha(token_dir/'provenance.json')!=checked_token['provenance_sha256'] or sha(token_dir/'index.json')!=checked_token['index_sha256']:
        raise RuntimeError('token metadata changed')
    tm=checked_token['metadata']
    if not all((tm['single_image_context'],tm['train_only'],tm['split_hash_matches'],tm['input_hash_manifest_matches'],tm['entry_set_matches_training'],tm['heldout_overlap']==0)):
        raise RuntimeError('token provenance declaration invalid')
    if tm['checkpoint_path']!=str(TEACHER):raise RuntimeError('token checkpoint path differs')
    return dict(capture=capture,attention_dir=base/'attention',teacher_checkpoint=TEACHER,feature_cache_dir=token_dir,
                train_stems=sorted(train),context_membership=contexts,plan_sha=expected['plan'],
                manifest_sha=expected['manifest'],provenance_sha=expected['provenance'],receipt_sha=receipt_sha,
                teacher_token_cache_verified=True,token_receipt_sha=TOKEN_SHA,
                historical_teacher_weights_hash_verified=False, token_context_independently_verified=False)

def bind_inputs_to_model(config,arm,sources):
    """Pin teacher; block feature arms until genuine token/cache path is audited."""
    if arm not in ('N','Z','S','F','R','A','T','FA'):raise ValueError('unknown arm')
    if sources.get('capture') not in EXPECTED:raise RuntimeError('unverified sources')
    config.vggt_checkpoint=str(sources['teacher_checkpoint'])
    if arm in ('S','F','R','FA'):
        if not sources.get('teacher_token_cache_verified'): raise RuntimeError('feature cache identity/schema not verified')
        config.feature_cache_dir=str(sources['feature_cache_dir'])
        config.perceptual_target_source='matched_gt'
        config.perceptual_token_layer=-1
        config.perceptual_render_size=518
    return config
