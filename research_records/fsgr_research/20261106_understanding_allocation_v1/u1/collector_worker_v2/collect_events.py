#!/usr/bin/env python3
"""Read-only Slurm-backed event collector; no release or submission."""
import argparse,hashlib,json,os,re,subprocess,sys
from pathlib import Path

V19=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v19')
V19_PIN='c0c880f730ea4c9cf41c3abcc5975ee4f63f383ad3b744aaa14566cba3ffba69'
HEX=re.compile(r'^[0-9a-f]{64}$'); JOB=re.compile(r'^\d+(?:_\d+)?$')
class Refused(RuntimeError): pass

def read(path,expected):
    if not HEX.fullmatch(str(expected)): raise Refused('invalid expected SHA-256')
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
    with os.fdopen(fd,'rb') as f: raw=f.read()
    if hashlib.sha256(raw).hexdigest()!=expected: raise Refused('pinned file hash mismatch: '+str(path))
    return raw

def normalize_accounting(text):
    lines=[]
    for line in text.splitlines():
        if not line.strip():continue
        f=line.rstrip('|').split('|')
        if len(f)!=7 or f[5]!='ml_at_uva' or not (f[6]=='gpu' or f[6].startswith('gpu-')):raise Refused('unexpected accounting row/account/partition')
        lines.append('|'.join(f[:5]))
    return '\n'.join(lines)+'\n'

def main(contract_path,contract_sha,output_path,runner=subprocess.run):
    contract=json.loads(read(contract_path,contract_sha))
    required={'version','phase','mode','spec_sha256','manifest_sha256','source_sha256','input_sha256','jobs','events','devices','source_pin_sha256'}
    if set(contract)!=required or contract['version']!=1 or contract['phase']!='U2' or contract['mode']!='correctness':raise Refused('invalid contract schema')
    jobs=contract['jobs']
    if not isinstance(jobs,list) or not 1<=len(jobs)<=8 or len(jobs)!=len(set(jobs)) or any(not isinstance(j,str) or not JOB.fullmatch(j) for j in jobs):raise Refused('invalid complete job list')
    if contract['source_pin_sha256']!=V19_PIN:raise Refused('unexpected collector implementation pin')
    pins=json.loads(read(V19/'SOURCE_PIN.json',V19_PIN))
    for name,sha in pins.items():
        if Path(name).name!=name:raise Refused('invalid source path')
        read(V19/name,sha)
    for key in ('spec_sha256','manifest_sha256','source_sha256','input_sha256'):
        if not HEX.fullmatch(str(contract[key])):raise Refused('invalid contract digest')
    if set(contract['events'])!={'A','T'} or set(contract['devices'])!=set(jobs):raise Refused('incomplete event or device inventory')
    for job in jobs:
        d=contract['devices'][job]
        if set(d)!={'path','sha256'}:raise Refused('invalid device receipt binding')
        rec=json.loads(read(d['path'],d['sha256']))
        if rec.get('slurm_id')!=job or rec.get('gpu_type')!='NVIDIA RTX A6000' or rec.get('account')!='ml_at_uva':raise Refused('device receipt mismatch: '+job)
    cmd=['sacct','-X','-P','-n','-j',','.join(jobs),'--format=JobID,State,ElapsedRaw,AllocTRES,ExitCode,Account,Partition']
    proc=runner(cmd,check=False,capture_output=True,text=True,timeout=30)
    if proc.returncode!=0:raise Refused('sacct failed: '+proc.stderr.strip())
    accounting=normalize_accounting(proc.stdout)
    sys.path.insert(0,str(V19))
    from event_receipts import collect
    frozen={k:contract[k] for k in ('spec_sha256','manifest_sha256','source_sha256','input_sha256','jobs')}
    frozen['accounting_sha256']=hashlib.sha256(accounting.encode()).hexdigest()
    a=contract['events']['A'];t=contract['events']['T']
    if set(a)!={'path','sha256'} or set(t)!={'path','sha256'}:raise Refused('invalid event bindings')
    result=collect(a['path'],a['sha256'],t['path'],t['sha256'],frozen=frozen,accounting_text=accounting)
    result.update(contract_sha256=contract_sha,accounting_sha256=frozen['accounting_sha256'],accounting_command=cmd,accounting_rows=accounting.splitlines(),limitations=['Job inventory completeness and same-user receipt provenance are not independently proven.','No quality result or phase release.'])
    fd=os.open(output_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(fd,'w') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--contract',required=True);p.add_argument('--contract-sha256',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    try: main(args.contract,args.contract_sha256,args.output)
    except Exception as exc: print(f'COLLECTION_REFUSED: {type(exc).__name__}: {exc}',file=sys.stderr);sys.exit(1)
