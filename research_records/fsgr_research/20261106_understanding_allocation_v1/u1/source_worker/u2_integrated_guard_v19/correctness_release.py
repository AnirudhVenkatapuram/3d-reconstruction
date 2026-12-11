"""Master-document binding; no scientific release and no executable probe yet."""
import hashlib,json
from pathlib import Path
from worker_skeleton import NotReleased

# Deliberately outside the source snapshot: avoids a hash cycle between the
# snapshot and a master-authored document that references that snapshot.
TRUST_PATH=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/MASTER_U2_CORRECTNESS_TRUST.json')
EXECUTION_IMPLEMENTED=False

def _read_pinned(path,expected):
    if not isinstance(expected,str) or len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):raise NotReleased('invalid document hash')
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:raise NotReleased('document hash mismatch')
    try:obj=json.loads(raw)
    except (ValueError,UnicodeDecodeError) as exc:raise NotReleased('invalid document') from exc
    if not isinstance(obj,dict):raise NotReleased('document must be an object')
    return obj

def validate_binding(candidate,bounds):
    try:
        trust=json.loads(TRUST_PATH.read_bytes())
        required={'phase','issued_by','u1_decision_path','u1_decision_sha256','spec_path','spec_sha256','manifest_path','manifest_sha256','release_path','release_sha256','source_manifest_sha256'}
        if not isinstance(trust,dict) or set(trust)!=required or trust['phase']!='U2' or trust['issued_by']!='master':raise NotReleased('invalid master trust anchor')
        decision=_read_pinned(trust['u1_decision_path'],trust['u1_decision_sha256'])
        spec=_read_pinned(trust['spec_path'],trust['spec_sha256'])
        manifest=_read_pinned(trust['manifest_path'],trust['manifest_sha256'])
        release=_read_pinned(trust['release_path'],trust['release_sha256'])
        if decision.get('phase')!='U1' or decision.get('decision')!='PASS' or decision.get('issued_by')!='master':raise NotReleased('U1 PASS required')
        if spec.get('phase')!='U2' or spec.get('status')!='FROZEN' or spec.get('mode')!='correctness':raise NotReleased('frozen correctness spec required')
        if spec.get('manifest_sha256')!=trust['manifest_sha256'] or spec.get('source_manifest_sha256')!=trust['source_manifest_sha256']:raise NotReleased('spec pin mismatch')
        if candidate.snapshot_sha!=trust['source_manifest_sha256']:raise NotReleased('candidate source mismatch')
        if release.get('phase')!='U2' or release.get('decision')!='CORRECTNESS_RELEASE' or release.get('issued_by')!='master':raise NotReleased('written correctness release required')
        for field in ('u1_decision_sha256','spec_sha256','manifest_sha256','source_manifest_sha256'):
            if release.get(field)!=trust[field]:raise NotReleased('release binding mismatch: '+field)
        if manifest.get('phase')!='U2' or manifest.get('mode')!='correctness':raise NotReleased('correctness manifest required')
        probes=manifest.get('probes')
        if not isinstance(probes,list) or not 1<=len(probes)<=8:raise NotReleased('invalid probe count')
        ids=set();seconds=0
        for probe in probes:
            if not isinstance(probe,dict) or set(probe)!={'id','task_id','start_step','end_step','event_step','max_gpu_seconds'}:raise NotReleased('invalid probe schema')
            ident=probe['id'];n=probe['max_gpu_seconds']
            if not isinstance(ident,str) or not ident or ident in ids or type(n) is not int or n<=0 or (probe['start_step'],probe['end_step'],probe['event_step'])!=(1001,1100,1100):raise NotReleased('invalid probe identity or bound')
            ids.add(ident);seconds+=n
        if seconds>14400 or type(spec.get('shared_preparation_max_gpu_seconds')) is not int or spec['shared_preparation_max_gpu_seconds']<0 or seconds+spec['shared_preparation_max_gpu_seconds']>14400:raise NotReleased('correctness cap exceeded')
        matches=[p for p in probes if p['task_id']==candidate.row['task_id']]
        if len(matches)!=1 or (bounds.start_step,bounds.end_step,bounds.event_step)!=(1001,1100,1100):raise NotReleased('task not uniquely authorized')
        return {'u1_decision_sha256':trust['u1_decision_sha256'],'spec_sha256':trust['spec_sha256'],'manifest_sha256':trust['manifest_sha256'],'source_manifest_sha256':trust['source_manifest_sha256'],'probe_id':matches[0]['id']}
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        raise NotReleased('missing or invalid trusted correctness documents') from exc

def authorize_correctness(*,release,candidate,bounds):
    if release is not None:raise NotReleased('caller-provided release is not trusted')
    validate_binding(candidate,bounds)
    if not EXECUTION_IMPLEMENTED:raise NotReleased('correctness executor remains unimplemented and unreleased')
    raise NotReleased('scientific and full-fit execution are prohibited')
