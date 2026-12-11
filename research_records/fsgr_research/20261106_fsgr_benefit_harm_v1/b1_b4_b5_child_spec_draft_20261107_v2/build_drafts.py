"""Prepare provisional B4/B5 child-spec copies; no scientific execution."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
ARMS=('C00','C10','C01','C11','CS')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def pin(relative):
    path=BASE/relative
    return {'path':str(path),'sha256':sha(path)}


def expected(phase):
    if phase=='B4':
        return {(scene,seed,0,arm,context,'splatfacto','vggt')
                for scene in ('bicycle','garden','room','train','truck','playroom') for seed in (42,43)
                for context in ('off','aligned') for arm in ARMS} | {
               (scene,seed,0,'N','off','splatfacto','vggt')
                for scene in ('bicycle','garden','room','train','truck','playroom') for seed in (42,43)}
    if phase=='B5':
        return {(scene,seed,0,arm,context,engine,objective)
                for scene in ('bicycle','train') for seed in (42,43) for context in ('off','aligned')
                for arm in ARMS for engine,objective in (('standalone','vggt'),('splatfacto','lpips_alex'))}
    raise ValueError('unsupported phase')


def build(phase):
    ledger_path=BASE/'PLANNED_TASKS_v1.json'; ledger=read(ledger_path)
    source_rows=[r for r in ledger['rows'] if r.get('phase')==phase]
    expected_rows=expected(phase)
    actual={(r['scene'],r['seed'],r['repeat'],r['arm'],r['context'],r['engine'],r['objective']) for r in source_rows}
    if len(source_rows)!=len(expected_rows) or len(actual)!=len(source_rows) or actual!=expected_rows:
        raise RuntimeError('ledger does not equal the fixed factorial')
    if any(r.get('status')!='NOT_RELEASED' for r in source_rows):
        raise RuntimeError('planned phase contains a released row')
    identity=read(BASE/'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITY_RECEIPT.json')
    if identity['status']!='PROSPECTIVE_IDENTITIES_FIXED_NOT_INPUT_LOCK' or not all(x['available'] for x in identity['scenes'].values()):
        raise RuntimeError('fixed scene identity receipt missing')
    evidence={name:pin(path) for name,path in {
        'fixed_split_identities':'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITIES.json',
        'fixed_identity_receipt':'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITY_RECEIPT.json',
        'b3_child_spec_draft':'b1_b3_child_spec_draft_20261107_v1/B3_CHILD_SPEC_DRAFT.json',
        'half_shift_composition_cpu':'b1_b3_half_composed_20261107_v1/RECEIPT.md',
        'prior_code_transfer_audit':'b1_master_20261107_v2/PRIOR_CODE_TRANSFER_AUDIT.md',
        'lpips_training_view_draft':'b1_master_20261107_v2/LPIPS_CALIBRATION_VIEWS_DRAFT.json',
        'lpips_calibration_candidate':'b1_master_20261107_v2/lpips_calibration.py',
        'confirmation_analysis_candidate':'b1_master_20261107_v2/confirmation_contrasts.py',
        'precision_note':'b1_master_20261107_v2/CONFIRMATION_PRECISION_NOTE.md',
        'camera_convention':'B1_CAMERA_CONVENTION_20261107.json',
        'user_sequence':'b1_master_20261107_v2/USER_APPROVED_SEQUENCING.md',
    }.items()}
    rows=[]
    for r in source_rows:
        x=dict(r);x['source_hash']=None;x['input_hash']=None;x['child_spec_hash']=None
        x['release_authority']=False;rows.append(x)
    common={'status':'DRAFT_NOT_FROZEN_NOT_RELEASED','phase':phase,'release_authority':False,
        'planned_ledger':{'path':str(ledger_path),'sha256':sha(ledger_path)},'evidence':evidence,
        'fixed_scenes_and_split_candidates':identity['scenes'],
        'no_replacement':'no scene/split/seed/setting replacement based on outcomes',
        'controls':{'N':'actual native, included only in B4 with map off',
                    'C00':'live-graph sham, rgb parameters and direct ADC',
                    'C10':'rgb+feature parameters, rgb direct ADC',
                    'C01':'rgb parameters, rgb+feature direct ADC; diagnostic',
                    'C11':'rgb+feature parameters and direct ADC',
                    'CS':'rgb+feature parameters, globally norm-scaled rgb ADC; not matched-count'},
        'contexts':['off','aligned'],'primary_heldout_metric':'DreamSim per-run heldout mean, lower is better',
        'secondary':['PSNR','SSIM','LPIPS','worst-20%-view DreamSim','per-view effects','counts','timing','memory','failures'],
        'analysis_family':{'effects':'E_m=Y_C11,m-Y_C00,m','interaction':'D=E_aligned-E_off',
             'route':'R_aligned=Y_C11,aligned-Y_C10,aligned',
             'scalar':'K_aligned=Y_C11,aligned-Y_CS,aligned',
             'five_contrasts':['D','E_off','E_aligned','R_aligned','K_aligned'],
             'default_intervals':'simultaneous 95% family via five Bonferroni 99% paired scene-level t intervals, df=5',
             'direction_and_claim':'freeze after B3 and before B4 fresh outcomes',
             'reversal':'E_off and E_aligned separately supported with opposite signs and each magnitude >=0.005',
             'engineering_margins':{'mean_dreamsim':0.005,'tail_dreamsim':0.010},
             'caveat':'not human perception thresholds; 6 scenes do not guarantee precision'},
        'exposure':'fit/teacher exclude held-out target RGB; disclose official target-assisted SfM and unknown initialization exposure',
        'missing':['no B3 gate/claim freeze','no real B4/B5 trainer, per-row input/source/spec locks, GPU correctness, or cost result',
                   'external loader/mask/teacher/camera/calibration/exposure/full-byte CPU gate remains before B4',
                   'train/truck resize convention has documented unresolved provenance',
                   'fit runtime previously about 12 GPU-hours; target paths unmeasured against one-hour fit cap',
                   'all row source/input/child hashes null; no release authority'],
        'rows':rows}
    if phase=='B4':
        common.update(fit_count=132,budget={'phase_gpu_hours':138,'preparation_correctness_gpu_hours':6,
            'fits_scoring_gpu_hours':132,'per_fit_including_scoring_gpu_hours':1,'max_global_project_gpus':2},
            initialization='strong supplied SfM; all paired routes must share the properly restored state',
            gate='B1/B2/B3 passed; before fresh outcomes freeze claim and direction; complete external-scene CPU gate then B4 GPU correctness and CPU release',
            scope='six scenes with two seeds; paired scene-level family inference; conflicts and uncertain intervals preserved')
    else:
        common['analysis_family']['default_intervals'] = (
            'descriptive per-scene/seed directions and magnitudes only; no new scene-population inference')
        common['analysis_family']['caveat'] = 'two reused scenes do not support population-level significance'
        common['analysis_family']['reversal'] = 'B5 alone does not establish sign reversal'
        common.update(fit_count=80,budget={'phase_gpu_hours':84,'preparation_correctness_gpu_hours':4,
            'fits_scoring_gpu_hours':80,'per_fit_including_scoring_gpu_hours':1,'max_global_project_gpus':2},
            panels={'A':{'engine':'standalone','objective':'vggt','changed':'implementation only'},
                    'B':{'engine':'splatfacto','objective':'lpips_alex','changed':'feature objective only'}},
            lpips_coefficient='not measured: frozen ratio of median beta*VGGT RGB gradient norm to median unweighted LPIPS RGB gradient norm across 16 predetermined training views (8 per t02/t04 seed42 step1000); zero/nonfinite fails',
            lpips_reporting='LPIPS is training-aligned secondary metric in panel B; DreamSim remains primary',
            gate='B4 scientific pass and B5 source/data/correctness/CPU release; never choose transfer by fresh outcomes',
            scope='bicycle/train only; report each scene/seed, no new broad scene-population significance claim')
        common['missing'].extend(['LPIPS coefficient not measured/frozen; no replacement or quality sweep',
            'standalone density implementation still lacks route/map controls, restored state, target exclusion and 5M resource guard',
            'standalone shares gsplat renderer; it is not renderer-independent'])
    return common


if __name__=='__main__':
    for phase in ('B4','B5'):
        out=ROOT/f'{phase}_CHILD_SPEC_DRAFT.json'
        with out.open('x') as f:json.dump(build(phase),f,indent=2);f.write('\n')
