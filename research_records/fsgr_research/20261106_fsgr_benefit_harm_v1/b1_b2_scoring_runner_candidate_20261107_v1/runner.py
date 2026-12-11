#!/usr/bin/env python3
"""B2 prospective scoring orchestrator. No real adapter is included; never released."""
import hashlib, json, math, os, sys
from pathlib import Path

METRICS=('dreamsim','psnr','ssim','lpips')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def check_bindings(spec, trusted_receipt_sha, files):
    # Caller obtains trusted_receipt_sha from a separate frozen phase-release authority.
    if not trusted_receipt_sha or sha(files['release_receipt']) != trusted_receipt_sha:
        raise ValueError('missing or mismatched independent release receipt')
    receipt=json.loads(Path(files['release_receipt']).read_text())
    if receipt.get('status')!='B2_SCORING_RELEASED' or receipt.get('spec_sha256')!=sha(files['spec']):
        raise ValueError('release receipt does not authorize this exact spec')
    if spec.get('phase')!='B2' or spec.get('split')!='validation' or spec.get('fit_target') is not False:
        raise ValueError('phase/split/fit')
    if spec.get('final_step') != spec.get('prespecified_final_step') or type(spec.get('final_step')) is not int:
        raise ValueError('checkpoint final step')
    required=('checkpoint','config','train_manifest','teacher_manifest','validation_manifest','train_receipt','teacher_receipt','metric_adapter','dreamsim_weights','lpips_weights','protocol')
    for name in required:
        item=spec.get('files',{}).get(name,{})
        if not isinstance(item,dict) or not item.get('path') or not item.get('sha256') or sha(item['path'])!=item['sha256']:
            raise ValueError('missing or mismatched '+name)
    data={name:json.loads(Path(spec['files'][name]['path']).read_text()) for name in ('train_manifest','teacher_manifest','validation_manifest')}
    groups={}
    for name,views in data.items():
        if not isinstance(views,list) or not views:raise ValueError(name+' empty')
        ids=[]; hashes=[]
        for v in views:
            if not isinstance(v,dict) or not isinstance(v.get('id'),str) or not v['id'] or not isinstance(v.get('sha256'),str) or len(v['sha256'])!=64:
                raise ValueError(name+' malformed')
            ids.append(v['id']);hashes.append(v['sha256'])
            if name=='validation_manifest' and (not v.get('path') or sha(v['path'])!=v['sha256']):raise ValueError('validation image hash mismatch')
        if len(ids)!=len(set(ids)):raise ValueError(name+' duplicate IDs')
        groups[name]=(set(ids),set(hashes))
    for name in ('train_manifest','teacher_manifest'):
        if groups[name][0]&groups['validation_manifest'][0] or groups[name][1]&groups['validation_manifest'][1]:raise ValueError(name+' overlaps validation')
    for name in ('train_receipt','teacher_receipt'):
        r=json.loads(Path(spec['files'][name]['path']).read_text())
        key='train_manifest' if name=='train_receipt' else 'teacher_manifest'
        if r.get('status')!='VERIFIED' or r.get('manifest_sha256')!=spec['files'][key]['sha256'] or r.get('row_id')!=spec.get('row_id'):
            raise ValueError(name+' unbound')
    return data['validation_manifest']

def verify_rows(expected, observed):
    if len(observed)!=len(expected):raise ValueError('view count mismatch')
    for view,row in zip(expected,observed):
        if row.get('id')!=view['id'] or set(row.get('metrics',{}))!=set(METRICS):raise ValueError('ordered IDs/metric family')
        if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) for v in row['metrics'].values()):raise ValueError('nonfinite metric')
    return observed

def main():
    # Deliberately hard-disabled: exposure-chain verification, actual rendering,
    # pinned metric state verification and safe output journaling are not integrated.
    raise SystemExit('NOT RELEASED: real scoring adapter and verified release chain not implemented')
if __name__=='__main__':main()
