"""CPU read-only audit: construct DRAFT source ledger, never release."""
import hashlib,json
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent
TARGET=BASE/'b1_growth_timing_probe_20261107_v4'
LEGACY=BASE.parent/'20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
STAGE=Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1')
ENV=Path('/home/qzf7nj/.conda/envs/ns2/lib/python3.11/site-packages')
LEGACY_SHA='75bb0c10578ca92a133ccffb0763aa8adc9956739aaa84c8c7474cc8d0022b88'
PLAN_SHA='73134e36e68a0a82842002f2a5e444b760c88a96a2110fc81976880f0bedef5b'
PREFIX_SHA='1b3fd659e0b3640442038cedf0db2359587cc9999f4262bc6b5105987af65b68'
INSTALLED={'nerfstudio/engine/trainer.py':'dea32c3450b8e880a14a4c47f109abb8cd8a14e2e8e9875aca56abb68b0b2a99','gsplat/strategy/default.py':'21e28f5c3782765a73388e5867078c0fc4f02f7f8eafd87c714f4535df8d8c63','gsplat/strategy/ops.py':'dd2d9b1c8ba5993115d23cc8d5e43153d03c4dcb5979297e2015eaae81b4828b'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pinned(path,expected):
    observed=sha(path)
    if observed!=expected:raise RuntimeError('external pin mismatch: '+str(path))
    return observed

def build():
    local={str(p.resolve()):sha(p) for p in sorted(TARGET.glob('*.py')) if not p.name.startswith('test_') and p.name!='launch_authority.py'}
    legacy_path=LEGACY/'SOURCE_PIN.json';pinned(legacy_path,LEGACY_SHA)
    legacy=json.loads(legacy_path.read_text())
    external={str(legacy_path.resolve()):LEGACY_SHA}
    for rel,expected in legacy.items():
        p=LEGACY/rel
        if not p.is_file():raise RuntimeError('missing historical manifest entry: '+str(p))
        external[str(p.resolve())]=pinned(p,expected)
    plan=STAGE/'PLAN.json';pinned(plan,PLAN_SHA);plan_data=json.loads(plan.read_text())
    external[str(plan.resolve())]=PLAN_SHA
    root=STAGE/'source'
    for rel,expected in plan_data['source_sha256'].items():
        p=root/rel;external[str(p.resolve())]=pinned(p,expected)
    prefix=STAGE/'prefixes/seed42/paired_prefix.json';pinned(prefix,PREFIX_SHA)
    meta=json.loads(prefix.read_text());external[str(prefix.resolve())]=PREFIX_SHA
    for rel,expected in INSTALLED.items():external[str((ENV/rel).resolve())]=pinned(ENV/rel,expected)
    references={'checkpoint':{'path':meta['checkpoint'],'recorded_sha256':meta['checkpoint_sha256'],'content_rehashed':False},
        'sidecar':{'path':str(prefix.parent/'sidecar.pt'),'recorded_sha256':meta['sidecar_sha256'],'content_rehashed':False},
        'initialization':{'path':plan_data['initializations']['42'],'recorded_sha256':plan_data['input_sha256'].get(plan_data['initializations']['42']),'content_rehashed':False},
        'historical_input_inventory':{'source':str(plan.resolve()),'entries':plan_data['input_sha256'],'content_rehashed':False},
        'source_references_not_resolved':['active teacher authority and class/transitive VGGT source','teacher config and model bytes and HF snapshot symlink/blob mapping','feature-cache and guide bytes, metadata and train/heldout exposure','verified live training camera input catalog and bytes','python executable, all installed packages, native shared libraries and CUDA environment','sacct budget, global GPU registry, scheduler/cgroup evidence','master authority and release receipt'],}
    return {'status':'DRAFT_INDEPENDENT_CPU_AUDIT_NOT_RELEASED','target':str(TARGET.resolve()),'authority':None,
            'local_sources_observed_sha256':local,'external_sources_and_small_metadata_verified_sha256':external,
            'input_references_recorded_not_rehashed':references,
            'launcher_authority_excluded':str((TARGET/'launch_authority.py').resolve()),
            'notes':'Inventory is not an execution lock: no full dependency closure, independently pinned authority, or GPU permission.'}
if __name__=='__main__':print(json.dumps(build(),indent=2,sort_keys=True))
