"""CPU-only calibration v3 draft inventory; no authority or large input reads."""
import ast,hashlib,json
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent
TARGET=BASE/'b1_lpips_rgb_calibration_20261107_v3'
PINS={'b1_master_20261107_v2/LPIPS_CALIBRATION_VIEWS_DRAFT.json':'0fb26e5240575d3f2827d355056d180f16052738fd0cdfdcf009cc7e20fc6ed6',
      'b1_discovery_data_audit_20261107_v2/RESULT_22611991.json':'63a8106859352b3b780ad670c7ff61928eae3cb7780c5aebe3609e55053fc54e',
      'b1_master_20261107_v2/lpips_calibration.py':'3166296d621df463735a33869eac538abb942dfae864184d08268331d2346e06'}
EXPECTED_COMPONENTS={'fsgr_model':'9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64','fsgr_losses':'f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4','vggt_weights':'f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e','vggt_config':'a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855','lpips_source':'b647ed2ab4d466228931ccd70fa1ef51de61dd9b7cfc308ebdb28e3d4bada88a','lpips_alex_weights':'df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0','alexnet_backbone':'7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(path,expected):
    if sha(path)!=expected:raise RuntimeError('external pin mismatch: '+str(path))
    return expected

def build():
    tree=ast.parse((TARGET/'calibration_candidate.py').read_text())
    actual=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXPECTED_COMPONENTS' for t in node.targets))
    if actual!=EXPECTED_COMPONENTS:raise RuntimeError('component-reference constants differ from actual v3 source')
    local={str(p.resolve()):sha(p) for p in sorted(TARGET.glob('*.py')) if not p.name.startswith('test_')}
    external={str((BASE/rel).resolve()):pin(BASE/rel,h) for rel,h in PINS.items()}
    draft_path=TARGET/'SPEC_DRAFT.json';draft=json.loads(draft_path.read_text())
    if draft.get('num_training_views')!=16 or len(draft.get('rows',[]))!=16:raise RuntimeError('calibration rows incomplete')
    views=[];prefixes={}
    for row in draft['rows']:
        if row['capture'] not in ('t02','t04') or row['seed']!=42 or row['checkpoint_step']!=1000:raise RuntimeError('unexpected row')
        meta=Path(row['prefix_metadata_path']);expected=row['prefix_metadata_sha256_recorded'];pin(meta,expected)
        external[str(meta.resolve())]=expected
        data=json.loads(meta.read_text())
        prefixes[row['capture']]={'metadata_path':str(meta.resolve()),'metadata_sha256':expected,
            'checkpoint_path':data['checkpoint'],'checkpoint_sha256_recorded':data['checkpoint_sha256'],
            'sidecar_path':str(meta.parent/'sidecar.pt'),'sidecar_sha256_recorded':data['sidecar_sha256'],
            'large_file_content_rehashed':False}
        views.append({'capture':row['capture'],'relative_train_view':row['path'],'rgb_sha256_recorded':row['rgb_sha256_recorded'],'bytes_rehashed':False})
    if {cap:sum(r['capture']==cap for r in views) for cap in ('t02','t04')}!={'t02':8,'t04':8}:raise RuntimeError('wrong capture counts')
    return {'status':'DRAFT_CPU_SOURCE_AUDIT_NOT_RELEASED','target':str(TARGET.resolve()),'authority':None,
       'local_sources_observed_sha256':local,'external_small_metadata_and_sources_verified_sha256':external,
       'spec_draft_sha256_observed':sha(draft_path),'prefix_references_recorded_not_rehashed':prefixes,'training_view_references_not_rehashed':views,
       'component_hashes_recorded_not_revalidated':EXPECTED_COMPONENTS,
       'unresolved':['actual two-capture trainer/view provider and complete-state digest','active teacher authority, canonical snapshot alias and all VGGT source and byte locks','actual LPIPS implementation source/weights/runtime and transforms; do not infer identity from component digest','training RGB/cache bytes, camera map, split exposure, teacher contexts','checkpoint/sidecar bytes and native RNG/strategy bindings','runtime packages, CUDA/shared objects, launcher/scheduler/cgroup/accounting','independently pinned master release authority']}
if __name__=='__main__':print(json.dumps(build(),indent=2,sort_keys=True))
