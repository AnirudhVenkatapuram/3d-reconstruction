#!/usr/bin/env python3
"""Metadata-only candidate: validate prospective scoring manifest, never score."""
import json, re, sys

HEX=re.compile(r'^[0-9a-f]{64}$')
METRICS={'dreamsim','psnr','ssim','lpips'}
def check(m):
    errors=[]
    def require(condition, message):
        if not condition: errors.append(message)
    def digest(v): return isinstance(v,str) and bool(HEX.fullmatch(v))
    require(m.get('phase')=='B2' and m.get('split')=='validation','phase/split')
    require(m.get('row_id') and m.get('capture') in ('t02','t04'),'row identity')
    require(m.get('release_authorized') is True and digest(m.get('release_receipt_sha256')),'release receipt missing')
    for k in ('checkpoint_sha256','training_receipt_sha256','config_sha256','validation_manifest_sha256','train_manifest_sha256','teacher_manifest_sha256','evaluator_source_sha256','protocol_sha256'):
        require(digest(m.get(k)),k)
    require(type(m.get('checkpoint_step')) is int and m['checkpoint_step']>=0 and m.get('checkpoint_step')==m.get('prespecified_final_step'),'final checkpoint step')
    require(m.get('final_checkpoint_selection')=='prespecified_final_step','checkpoint selection')
    groups={}
    for k in ('validation','train','teacher'):
        rows=m.get(k+'_views'); good=isinstance(rows,list) and len(rows)>0 and all(isinstance(x,dict) and isinstance(x.get('id'),str) and x['id'] and digest(x.get('sha256')) for x in rows)
        require(good,k+' views missing/invalid')
        if good:
            ids=[x['id'] for x in rows]; hashes=[x['sha256'] for x in rows]
            require(len(ids)==len(set(ids)),k+' duplicated view ID')
            groups[k]=(set(ids),set(hashes))
    if len(groups)==3:
        for k in ('train','teacher'):
            require(not groups['validation'][0]&groups[k][0],k+' validation ID overlap')
            require(not groups['validation'][1]&groups[k][1],k+' validation content overlap')
    require(m.get('target_camera_or_appearance_optimization') is False,'target fitting')
    require(m.get('reporting_test_access') is False,'reporting access')
    metrics=m.get('metrics',{})
    require(isinstance(metrics,dict) and set(metrics)==METRICS,'metric family')
    if isinstance(metrics,dict):
        for name in METRICS:
            q=metrics.get(name,{})
            if not isinstance(q,dict): errors.append(name+' specification');continue
            require(all(isinstance(q.get(x),str) and q[x] for x in ('implementation','version','preprocessing','reduction','direction')) and digest(q.get('source_sha256')),name+' implementation lock')
            if name in ('dreamsim','lpips'): require(digest(q.get('weights_sha256')),name+' weight lock')
            require(q.get('direction')==('lower' if name in ('dreamsim','lpips') else 'higher'),name+' direction')
    require(m.get('retain_all_per_view_metrics') is True and m.get('retain_all_conflicts') is True,'conflict retention')
    require(m.get('scoring_runner_sha256') and digest(m.get('scoring_runner_sha256')),'runner missing')
    return errors

def main():
    m=json.load(open(sys.argv[1])); errors=check(m)
    print(json.dumps({'status':'REJECT' if errors else 'METADATA_ONLY_PASS_NOT_RELEASE', 'errors':errors},indent=2))
    return bool(errors)
if __name__=='__main__':sys.exit(main())
