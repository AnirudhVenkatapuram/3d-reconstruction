"""Build a versioned B3 planning child spec. This cannot release any work."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def pin(relative):
    path=BASE/relative
    return {'path':str(path),'sha256':sha(path)}


def build():
    ledger_path=BASE/'PLANNED_TASKS_v1.json'
    ledger=read(ledger_path)
    source_rows=[r for r in ledger['rows'] if r.get('phase')=='B3']
    expected={(c,s,0,a,m) for c in ('t02','t04') for s in (42,43)
              for a in ('C00','C10','C01','C11','CS') for m in ('aligned','shifted')}
    actual={(r['scene'],r['seed'],r['repeat'],r['arm'],r['context']) for r in source_rows}
    if len(source_rows)!=40 or len(actual)!=40 or actual!=expected:
        raise RuntimeError('planned B3 ledger does not have the exact 40-row factorial')
    if any(r.get('status')!='NOT_RELEASED' for r in source_rows):
        raise RuntimeError('a B3 ledger row is already released')
    input_path=BASE/'b1_discovery_data_audit_20261107_v2/RESULT_22611991.json'
    inputs=read(input_path)
    if inputs.get('status')!='PASS' or any(inputs['scenes'][c]['status']!='PASS' for c in ('t02','t04')):
        raise RuntimeError('existing discovery input receipt does not pass')
    prefixes={}
    for capture in ('t02','t04'):
        for entry in inputs['scenes'][capture]['prefixes']:
            for seed in (42,43):
                if Path(entry['path']).parent.name==f'seed{seed}':
                    prefixes[(capture,seed)]=entry
    if set(prefixes)!={(c,s) for c in ('t02','t04') for s in (42,43)}:
        raise RuntimeError('missing seed-specific prefix metadata')
    rows=[]
    for row in source_rows:
        item=dict(row)
        item['source_hash']=None;item['input_hash']=None;item['child_spec_hash']=None
        item['prefix_metadata']=prefixes[(row['scene'],row['seed'])]
        item['release_authority']=False
        rows.append(item)
    evidence={name:pin(path) for name,path in {
        'b2_config_receipt':'b1_master_20261107_v2/B2_CONFIG_RECEIPT_22612052.json',
        'discovery_audit_result':'b1_discovery_data_audit_20261107_v2/RESULT_22611991.json',
        'discovery_audit_receipt':'b1_master_20261107_v2/DISCOVERY_AUDIT_RECEIPT_22611991.json',
        'discovery_audit_lock_change':'b1_master_20261107_v2/DISCOVERY_V2_LOCK_CHANGE.md',
        'guide_audit_result':'b1_master_20261107_v2/GUIDE_AUDIT_RESULT.json',
        'guide_audit_receipt':'b1_master_20261107_v2/GUIDE_RECEIPT_22611778.json',
        'half_shift_binding':'b1_b3_half_shift_20261107_v1/half_shift_binding.py',
        'half_shift_map_hook':'b1_b3_half_shift_20261107_v1/map_training.py',
        'half_shift_composed_cpu_receipt':'b1_b3_half_composed_20261107_v1/RECEIPT.md',
        'feature_resource_guard':'b1_b3_resource_guard_20261107_v1/resource_guard.py',
        'route_contract':'b1_route_contract_v1/route_contract.py',
        'route_adapter':'b1_route_contract_v1/route_adapter.py',
        'teacher_guard':'b1_route_contract_v1/teacher_data_guard.py',
        'b2_draft':'b1_route_contract_v1/B2_SPEC_DRAFT_20261107.json',
        'user_sequence':'b1_master_20261107_v2/USER_APPROVED_SEQUENCING.md',
    }.items()}
    return {'status':'DRAFT_NOT_FROZEN_NOT_RELEASED','phase':'B3','release_authority':False,
        'planned_ledger':{'path':str(ledger_path),'sha256':sha(ledger_path)},
        'evidence':evidence,'fit_count':40,'counts':{'captures':2,'seeds':2,'contexts':2,'arms':5,'repeats_per_cell':1},
        'scenes':['t02','t04'],'seeds':[42,43],'repeat':0,
        'arm_routing':{'C00':{'parameters':'rgb','adc':'rgb'},'C10':{'parameters':'rgb+feature','adc':'rgb'},
                       'C01':{'parameters':'rgb','adc':'rgb+feature'},'C11':{'parameters':'rgb+feature','adc':'rgb+feature'},
                       'CS':{'parameters':'rgb+feature','adc':'globally norm-scaled rgb'}},
        'contexts':{'aligned':'full-frame bilinear aligned attention times current-error rank priority',
                    'shifted':'resize aligned map then cyclic roll by (H//2,W//2), histogram preserved, before current-error priority; discovery null only'},
        'shared_recipe':{'feature_objective':'VGGT matched_gt final-token cosine plus MSE','beta':1e-5,'feature_period_steps':1,
            'saliency_weighted_rgb':False,'dropout':False,'growth_policy':'FeatureSteeredStrategy',
            'growth_map_strength':.25,'algorithmic_max_gaussians':0,'population_resource_abort':5000000,
            'start':'restored native step 1000; begin at step 1001','end_step':29999,
            'evaluation':'existing discovery validation IDs, not reporting-test metrics'},
        'reuse':'B2 map-off repeat averages for C00/C10/C01/C11; no CS map-off discovery estimate',
        'budget':{'phase_gpu_hours':44,'preparation_and_correctness_gpu_hours':4,'fit_scoring_gpu_hours':40,
                  'per_fit_including_scoring_gpu_hours':1,'max_global_project_gpus':2},
        'required_before_release':['B1 PASS and B2 correctness/release/completed audited outcomes with written B3 scientific gate',
            'frozen B3 source/environment/teacher/exposure/data/row/spec hashes and complete task accounting',
            'real B3 constructor, full checkpoint/optimizer/strategy/RNG/camera restore and first RGB/photo-loss parity',
            'verified train-only teacher context and exact live gradient/statistic routing including CS and scaler',
            'audited crop/pad/resize/mask/camera registration and matched GT for every actually used render geometry',
            'same-state real GPU feature strategy/half-shift/resource guard and all-five-route integration',
            'demonstrate shifted map altered and histogram preserved at final render size and actual selection changes',
            'profile representative actual path and accounting; stop if phase/per-fit/global cap infeasible',
            'freeze source analysis, null and failure rules before B3 outcomes'],
        'unresolved':['not wired to actual trainer; CPU fixtures use fake renderer/teacher and test-only limits',
            'B2 configuration receipt does not establish B3 map-on or CS config',
            'live geometry guard, current-error/mask registration and complete actual teacher identity unverified',
            'historic 12h-per-fit runtime threatens 1h per fit; newer path unmeasured',
            'prior discovery v2 audit test/lock changed during job; retained incident limits launch-lock reproducibility',
            'all row source/input/child hashes null: not release authority'],
        'rows':rows}


if __name__=='__main__':
    out=ROOT/'B3_CHILD_SPEC_DRAFT.json'
    with out.open('x') as f:json.dump(build(),f,indent=2);f.write('\n')
