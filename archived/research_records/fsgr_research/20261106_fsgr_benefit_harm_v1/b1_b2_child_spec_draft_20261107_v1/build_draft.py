"""Build an unreleased B2 planning child spec without running the trainer."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent; BASE=ROOT.parent
ARMS=('N','Z','C00','C10','C01','C11')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def pin(relative):
    path=BASE/relative
    return {'path':str(path),'sha256':sha(path)}


def expected():
    return {(c,s,r,a,'off','splatfacto','vggt') for c in ('t02','t04') for s in (42,43)
            for r in (0,1) for a in ARMS}


def build():
    ledger_path=BASE/'PLANNED_TASKS_v1.json';ledger=read(ledger_path)
    source_rows=[r for r in ledger['rows'] if r.get('phase')=='B2']
    actual={(r['scene'],r['seed'],r['repeat'],r['arm'],r['context'],r['engine'],r['objective']) for r in source_rows}
    if len(source_rows)!=48 or len(actual)!=48 or actual!=expected():
        raise RuntimeError('planned B2 ledger is not the fixed 48-row factorial')
    if any(r.get('status')!='NOT_RELEASED' for r in source_rows):
        raise RuntimeError('a B2 ledger row is already released')
    input_path=BASE/'b1_discovery_data_audit_20261107_v2/RESULT_22611991.json';inputs=read(input_path)
    if inputs.get('status')!='PASS' or any(inputs['scenes'][c]['status']!='PASS' for c in ('t02','t04')):
        raise RuntimeError('existing metadata input receipt does not pass')
    config=read(BASE/'b1_master_20261107_v2/B2_CONFIG_RECEIPT_22612052.json')
    if config.get('status')!='PASS' or len(config.get('rows',[]))!=24 or any(r.get('status')!='PASS' for r in config['rows']):
        raise RuntimeError('expected 24-row constructor-only configuration audit')
    prefixes={}
    for capture in ('t02','t04'):
        for entry in inputs['scenes'][capture]['prefixes']:
            for seed in (42,43):
                if Path(entry['path']).parent.name==f'seed{seed}':prefixes[(capture,seed)]=entry
    if set(prefixes)!={(c,s) for c in ('t02','t04') for s in (42,43)}:
        raise RuntimeError('missing seed-specific prefix metadata')
    rows=[]
    for row in source_rows:
        x=dict(row);x['source_hash']=None;x['input_hash']=None;x['child_spec_hash']=None
        x['prefix_metadata']=prefixes[(row['scene'],row['seed'])];x['release_authority']=False;rows.append(x)
    evidence={name:pin(path) for name,path in {
        'prior_b2_draft':'b1_route_contract_v1/B2_SPEC_DRAFT_20261107.json',
        '24_config_receipt':'b1_master_20261107_v2/B2_CONFIG_RECEIPT_22612052.json',
        '24_config_result':'b1_b2_config_matrix_20261107_v1/RESULT_22612052.json',
        'discovery_audit_result':'b1_discovery_data_audit_20261107_v2/RESULT_22611991.json',
        'discovery_audit_receipt':'b1_master_20261107_v2/DISCOVERY_AUDIT_RECEIPT_22611991.json',
        'discovery_audit_lock_change':'b1_master_20261107_v2/DISCOVERY_V2_LOCK_CHANGE.md',
        'guide_audit_receipt':'b1_master_20261107_v2/GUIDE_RECEIPT_22611778.json',
        'guide_audit_result':'b1_master_20261107_v2/GUIDE_AUDIT_RESULT.json',
        'prefix_teacher_hash_receipt':'b1_input_hash_20261107/FINAL_RECEIPT_22608646.json',
        'source_inventory_receipt':'b1_master_20261107_v2/SOURCE_RECEIPT_22611866.json',
        'metric_weights_receipt':'b1_master_20261107_v2/METRIC_RECEIPT_22612225.json',
        'route_contract':'b1_route_contract_v1/route_contract.py',
        'route_adapter':'b1_route_contract_v1/route_adapter.py',
        'teacher_guard':'b1_route_contract_v1/teacher_data_guard.py',
        'mapoff_resource_guard':'b1_b2_resource_guard_20261107_v1/resource_guard.py',
        'combined_startup_receipt':'b1_combined_startup_20261107_v1/RECEIPT.md',
        'combined_startup_failures':'b1_combined_startup_20261107_v1/WATCHDOG_CPU_FAILURES.md',
        'lpips_training_view_draft':'b1_master_20261107_v2/LPIPS_CALIBRATION_VIEWS_DRAFT.json',
        'lpips_calibration_candidate':'b1_master_20261107_v2/lpips_calibration.py',
        'historical_gpu_accounting':'b1_master_20261107_v2/HISTORICAL_FEATURE_ACCOUNTING.json',
        'user_sequence':'b1_master_20261107_v2/USER_APPROVED_SEQUENCING.md',
    }.items()}
    return {'status':'DRAFT_NOT_FROZEN_NOT_RELEASED','phase':'B2','release_authority':False,
        'planned_ledger':{'path':str(ledger_path),'sha256':sha(ledger_path)},'evidence':evidence,
        'fit_count':48,'counts':{'captures':2,'seeds':2,'repeats':2,'arms':6,'contexts':1},
        'scenes':['t02','t04'],'seeds':[42,43],'repeats':[0,1],
        'contexts':['off'],'arms':{
          'N':{'parameters':'rgb','adc':'actual native strategy','meaning':'actual SplatfactoModel native'},
          'Z':{'parameters':'rgb','adc':'rgb','meaning':'guidance-disabled FSGR wrapper'},
          'C00':{'parameters':'rgb','adc':'rgb','meaning':'live-feature-graph sham'},
          'C10':{'parameters':'rgb+feature','adc':'rgb','meaning':'no direct feature ADC contribution'},
          'C01':{'parameters':'rgb','adc':'rgb+feature','meaning':'ADC-only diagnostic'},
          'C11':{'parameters':'rgb+feature','adc':'rgb+feature','meaning':'combined feature policy'}},
        'shared_recipe':{'feature_objective':'VGGT matched_gt final-token cosine plus MSE','beta':1e-5,
          'feature_period_steps':1,'saliency_weighted_rgb':False,'dropout':False,
          'feature_graph_requirement':'all controlled C arms execute same live feature and gradient captures',
          'density_strategy':'map-off native DefaultStrategy','algorithmic_max_gaussians':0,
          'population_resource_abort':5000000,'start':'restored native step 1000; begin step 1001',
          'end_step':29999,'evaluation':'existing t02/t04 validation; exclude reporting-test metrics'},
        'budget':{'phase_gpu_hours':52,'preparation_and_correctness_gpu_hours':4,'fit_scoring_gpu_hours':48,
                  'per_fit_including_scoring_gpu_hours':1,'max_global_project_gpus':2},
        'lpips_calibration':'before B2 scientific outcomes, measure ratio of medians of beta*VGGT to unweighted LPIPS rendered-RGB gradient norms on 16 predetermined training views (8/capture, seed 42, step 1000); zero/nonfinite fails; no quality sweep',
        'required_before_any_gpu_probe':['master B1 PASS; frozen source, input, teacher, guide, environment, row and child-spec identities',
          'verified whole-cluster project GPU inventory, central throttle <=2, actual account/partition and scheduler control',
          'reviewed CPU release gate and immutable launch authority/script/spec; candidate readiness flags currently false'],
        'required_before_scientific_release':['complete state restoration of parameters, optimizer bindings/state, schedulers, scaler, strategy, RNG, cameras/queues and first RGB/photo loss',
          'real A6000 same-state N/Z and all controlled arms; matched live frozen teacher fitting-only GT, nonzero intended gradients and zero applied sham paths',
          'verify signed/absolute projected gradient aggregation, visibility, scaler, callback order, shared extra computation and resource guard; no unauthorized state mutation',
          'representative timing and accounting including setup, teacher, late population and actual growth; reject if fit/phase/global cap cannot be met',
          'measure/freeze LPIPS calibration and preprocessing before outcomes; verify B2 metric environment',
          'CPU audit of correctness, all tasks, failures, terminal Slurm accounting and written B2 release decision'],
        'known_gaps':['24-row CPU config pass is not trainer setup, state restore, GPU parity or B2 release',
          'current combined-startup/probe readiness flags and master launch authority are blocked',
          'watchdog parent-death/descendant cleanup and scheduler cgroup behavior remain unresolved',
          'real N/Z and full teacher/route/resource composition, data/geometry binding and 5M guard need actual checks',
          'reported discovery input v2 job changed test/lock during execution; incident retained and launch-lock reproducibility limited',
          'historical token extraction weight hash unknown; no current train/teacher leakage is established',
          'historic 11h42m–12h42m allocated old feature fits threaten one-hour limit; new path not measured',
          'all per-row source/input/child hashes are null and do not authorize work'],
        'rows':rows}


if __name__=='__main__':
    out=ROOT/'B2_CHILD_SPEC_DRAFT.json'
    with out.open('x') as f:json.dump(build(),f,indent=2);f.write('\n')
