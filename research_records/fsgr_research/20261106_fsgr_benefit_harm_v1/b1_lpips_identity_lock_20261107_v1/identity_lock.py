"""Reconcile existing metadata only; never read image/checkpoint payloads."""
import hashlib
import json
import math
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
VIEW=BASE/'b1_master_20261107_v2/LPIPS_CALIBRATION_VIEWS_DRAFT.json'
AUDIT=BASE/'b1_discovery_data_audit_20261107_v2/RESULT_22611991.json'
RECEIPT=BASE/'b1_master_20261107_v2/DISCOVERY_AUDIT_RECEIPT_22611991.json'
EXPECTED={VIEW:'0fb26e5240575d3f2827d355056d180f16052738fd0cdfdcf009cc7e20fc6ed6',
          AUDIT:'63a8106859352b3b780ad670c7ff61928eae3cb7780c5aebe3609e55053fc54e',
          RECEIPT:'2aae835ddb97544f3716999b18f4ffb63c4021ea80a68df7a121e74f0f22ea5c'}
HEX=re.compile(r'^[0-9a-f]{64}$')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def reconcile(views,audit,metadata_loader,*,provenance_hash):
    if audit.get('status')!='PASS' or set(views.get('captures',{}))!={'t02','t04'}:
        raise ValueError('bad discovery audit status or capture inventory')
    if set(audit.get('scenes',{}))!={'t02','t04'}:raise ValueError('audit capture inventory differs')
    rows=[];prefixes={}
    for cap,counts in (('t02',(85,5,10)),('t04',(255,15,30))):
        item=audit['scenes'][cap];plan=views['captures'][cap]
        if item.get('status')!='PASS':raise ValueError(f'{cap}: scene audit incomplete')
        splits=item['splits'];train=splits['train'];val=splits['val'];test=splits['test']
        if tuple(map(len,(train,val,test)))!=counts or any(len(set(v))!=len(v) for v in (train,val,test)):
            raise ValueError(f'{cap}: split counts or uniqueness differ')
        if set(train)&set(val) or set(train)&set(test) or set(val)&set(test):
            raise ValueError(f'{cap}: fitting/heldout overlap')
        if plan['training_count']!=len(train):raise ValueError(f'{cap}: training count differs')
        hashes={x['name']:x['sha256'] for x in item['train_rgb']}
        if len(hashes)!=len(item['train_rgb']) or set(hashes)!=set(train) or not all(HEX.fullmatch(str(v)) for v in hashes.values()):
            raise ValueError(f'{cap}: audited training byte inventory incomplete')
        prov=plan['provenance'];prov_sha=plan['provenance_sha256']
        if item['metadata_sha256'].get(prov)!=prov_sha or provenance_hash(prov)!=prov_sha:
            raise ValueError(f'{cap}: recorded training provenance changed')
        sorted_train=sorted(train);ranks=[i*(len(train)-1)//7 for i in range(8)]
        chosen=plan['views']
        if (len(chosen)!=8 or [x['rank'] for x in chosen]!=ranks or
            [x['path'] for x in chosen]!=[sorted_train[i] for i in ranks]):
            raise ValueError(f'{cap}: selection differs from fixed lexicographic rank rule')
        options=[x for x in item['prefixes'] if Path(x['path']).parent.name=='seed42']
        if len(options)!=1:raise ValueError(f'{cap}: seed-42 metadata is missing/duplicated')
        prefix=options[0];meta,actual_hash=metadata_loader(prefix['path'])
        if (actual_hash!=prefix['metadata_sha256'] or meta.get('step')!=1000 or meta.get('next_step')!=1001 or
            meta.get('checkpoint_sha256')!=prefix['checkpoint_sha256_recorded'] or
            meta.get('sidecar_sha256')!=prefix['sidecar_sha256_recorded'] or
            meta.get('checkpoint')!=prefix['checkpoint'] or
            meta.get('first_forward',{}).get('stem') not in {Path(n).stem for n in train}):
            raise ValueError(f'{cap}: seed-42 prefix metadata differs from audit/fitting set')
        prefixes[cap]={'metadata_path':prefix['path'],'metadata_sha256':actual_hash,
                       'checkpoint_path':meta['checkpoint'],'checkpoint_sha256_recorded':meta['checkpoint_sha256'],
                       'sidecar_sha256_recorded':meta['sidecar_sha256'],'first_forward_stem_recorded':meta['first_forward']['stem'],
                       'seed':42,'step':1000,'actual_restore_verified':False}
        for entry in chosen:
            name=entry['path'];expected=entry['recorded_sha256']
            if hashes.get(name)!=expected:raise ValueError(f'{cap}: training image recorded digest mismatch: {name}')
            rows.append({'capture':cap,'path':name,'rank':entry['rank'],'input_sha256_recorded':expected,
                         'prefix_metadata_sha256':actual_hash,'seed':42,'checkpoint_step':1000,
                         'actual_trainer_camera_index':None,'runtime_input_hash':None,'release_authority':False})
    if len(rows)!=16 or len({(r['capture'],r['path']) for r in rows})!=16:
        raise ValueError('expected exactly 16 unique predetermined training identities')
    return {'status':'CANDIDATE_IDENTITY_LOCK_NOT_FROZEN_NOT_RELEASED','release_authority':False,
            'rows':rows,'prefixes':prefixes,'camera_binding_verified':False,
            'input_bytes_rehashed_by_this_task':False,'checkpoint_bytes_rehashed_by_this_task':False}


def main():
    for path,expected in EXPECTED.items():
        if sha(path)!=expected:raise RuntimeError(f'preexisting evidence changed: {path}')
    receipt=read(RECEIPT);audit=read(AUDIT)
    if receipt.get('status')!='PASS' or receipt.get('job_id')!='22611991' or receipt.get('result_sha256')!=EXPECTED[AUDIT] or audit.get('slurm_job_id')!='22611991':
        raise RuntimeError('B1 CPU audit receipt/result identity mismatch')
    result=reconcile(read(VIEW),audit,lambda path:(read(path),sha(path)),provenance_hash=sha)
    result['evidence']={str(k):v for k,v in EXPECTED.items()}
    result['limitations']=['discovery audit v2 test/lock changed during job; pinned incident preserved',
        'metadata/recorded image hashes only; no image or checkpoint bytes read in this task',
        'selected fitting identity does not establish actual trainer camera/batch binding or teacher behavior',
        'no master input/source lock, B1 PASS, GPU correctness or scientific release']
    out=ROOT/'IDENTITY_LOCK_CANDIDATE.json'
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')


if __name__=='__main__':main()
