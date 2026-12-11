"""Extract immutable selected observations; never reconstruct or execute config."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
RESULT=BASE/'b1_b2_config_matrix_20261107_v1/RESULT_22612052.json'
SPEC=BASE/'b1_b2_config_matrix_20261107_v1/SPEC.json'
RECEIPT=BASE/'b1_master_20261107_v2/B2_CONFIG_RECEIPT_22612052.json'
EXPECTED_RESULT='e5938991d1da6636b7bbfdd8ae0b84f8df6070ab74c0181811801e51cb0813c4'
EXPECTED_SPEC='96790509e309ee221c91345a27cdf812611198b1036bd0beb38ca50aa9dcfea6'
EXPECTED_RECEIPT='329c532415c9feed6f2493850f37c63452874f3b9233e6d34ba6856872458cb8'
ARMS=('N','Z','C00','C10','C01','C11')
FIELDS={'beta','densify_saliency_lambda','enable_perceptual_loss','feature_cache_dir','guidance_mode',
        'load_checkpoint','machine_seed','max_gaussians','max_num_iterations','model_target',
        'parser_downscale_factor','perceptual_every_n_steps','perceptual_render_size','perceptual_target_source',
        'perceptual_token_layer','reconstruction_objective','saliency_weighted_l1','target_source_path',
        'target_source_sha256','training_pack','use_absgrad','vggt_checkpoint'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
def digest(value):return hashlib.sha256(encoded(value)).hexdigest()


def extract(result):
    if result.get('job_id')!='22612052' or result.get('status')!='PASS':
        raise ValueError('expected completed 24-row CPU audit')
    expected={(c,s,a) for c in ('t02','t04') for s in (42,43) for a in ARMS}
    rows=result['rows'];keys={(x.get('capture'),x.get('seed'),x.get('arm')) for x in rows}
    if len(rows)!=24 or len(keys)!=24 or keys!=expected:raise ValueError('incomplete or duplicated audit matrix')
    selected=[]
    for outer in rows:
        r=outer.get('result',{});identity=(outer['capture'],outer['seed'],outer['arm'])
        if (outer.get('returncode')!=0 or r.get('status')!='PASS' or r.get('issues')!=[] or
            (r.get('capture'),r.get('seed'),r.get('arm'))!=identity or
            r.get('trainer_setup') is not False or r.get('checkpoint_deserialization') is not False or
            r.get('training') is not False or r.get('cuda_visible_devices')!=''):
            raise ValueError('row audit identity, completion, or no-execution proof differs')
        sr=r.get('source_receipt',{})
        if (set(r.get('fields',{}))!=FIELDS or
            (sr.get('capture'),sr.get('seed'),sr.get('arm'))!=identity or
            sr.get('status')!='CPU_PREPARED_NOT_RELEASED' or sr.get('trainer_setup') is not False or
            sr.get('restore_run') is not False or sr.get('scientific_fit') is not False or
            sr.get('hard_block_tests')!=['setup','train_iteration','train'] or
            any(not re.fullmatch(r'[0-9a-f]{64}',str(sr.get(k,''))) for k in
                ('b2_draft_sha256','checkpoint_sha256','sidecar_sha256','prefix_metadata_sha256',
                 'legacy_source_plan_sha256','legacy_manifest_sha256'))):
            raise ValueError('row selected fields or blocked source receipt invalid')
        observed={'capture':identity[0],'seed':identity[1],'arm':identity[2],
                  'fields_as_recorded':r['fields'],'source_receipt_as_recorded':r['source_receipt']}
        selected.append({'identity':{'capture':identity[0],'seed':identity[1],'arm':identity[2]},
                         'selected_observations':observed,'selected_observations_sha256':digest(observed),
                         'full_configuration_sha256':None,'runtime_state_sha256':None,'release_authority':False})
    return sorted(selected,key=lambda x:(x['identity']['capture'],x['identity']['seed'],x['identity']['arm']))


def main():
    for p,expected in ((RESULT,EXPECTED_RESULT),(SPEC,EXPECTED_SPEC),(RECEIPT,EXPECTED_RECEIPT)):
        if sha(p)!=expected:raise RuntimeError(f'audit evidence changed: {p}')
    result=json.loads(RESULT.read_text());receipt=json.loads(RECEIPT.read_text())
    if result.get('spec_sha256')!=EXPECTED_SPEC or receipt.get('result_sha256')!=EXPECTED_RESULT or receipt.get('status')!='PASS':
        raise RuntimeError('receipt, audit and spec links differ')
    rows=extract(result)
    lock={'status':'SELECTED_OBSERVATIONS_CANDIDATE_NOT_FROZEN_NOT_RELEASED','phase':'B1','release_authority':False,
          'scope':'selected fields recorded by CPU config audit; not the full configuration or runtime state',
          'audit_job_id':'22612052','source_result':str(RESULT),'source_result_sha256':EXPECTED_RESULT,
          'source_spec':str(SPEC),'source_spec_sha256':EXPECTED_SPEC,'master_receipt':str(RECEIPT),
          'master_receipt_sha256':EXPECTED_RECEIPT,'num_config_observations':24,'rows':rows,
          'unobserved':['full nested TrainerConfig, pipeline, dataparser, optimizer and scheduler settings',
             'actual Trainer.setup and runtime model/teacher/renderer/code state',
             'restored checkpoint, optimizer, strategy, scaler, RNG and camera queues',
             'GPU gradients/callbacks/geometry, elapsed accounting and actual heldout quality'],
          'notes':['fields ending in paths are recorded raw; string None was emitted by old inspector and is not normalized',
             'C arms share feature-on config observation but no route is executed by this audit',
             'per-row selected digest is not a complete configuration hash and authorizes no release']}
    with (ROOT/'SELECTED_CONFIG_OBSERVATIONS_CANDIDATE.json').open('x') as f:
        json.dump(lock,f,indent=2,sort_keys=True);f.write('\n')


if __name__=='__main__':main()
