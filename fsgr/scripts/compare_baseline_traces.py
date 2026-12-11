"""Compare paired baseline training trajectories; retain missing and failed cells."""
from pathlib import Path
import argparse, hashlib, json

def read(p):return json.loads(Path(p).read_text())
def trace(p):
    if not p.exists():return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
def first_mismatch(a,b,key):
    for x,y in zip(a,b):
        if x[key]!=y[key]:return dict(step=x['step'],native=x[key],disabled=y[key])
    return None

def compare(stage):
    plan=read(stage/'PLAN.json');rows=[]
    for seed in [43,44]:
      for protocol in ['reconstruction','heldout']:
        directory=stage/'cases'/f'{protocol}_seed{seed}';native,disabled=directory/'native',directory/'disabled'
        na,da=native/'initial_state_audit.json',disabled/'initial_state_audit.json'
        a,b=trace(native/'training_trace.jsonl'),trace(disabled/'training_trace.jsonl')
        row=dict(seed=seed,protocol=protocol,native_steps=len(a),disabled_steps=len(b),status='complete' if len(a)==len(b)==30000 else 'partial_or_missing',initial_states_equal=read(na)==read(da) if na.exists() and da.exists() else None)
        for key in ['camera_index','count','loss','losses']:row['first_'+key+'_divergence']=first_mismatch(a,b,key)
        row['loss_samples']=[dict(step=x['step'],native=x['loss'],disabled=y['loss'],difference=y['loss']-x['loss'],native_count=x['count'],disabled_count=y['count']) for x,y in zip(a,b) if x['step'] in [0,1,2,100,500,600,1000,3000,14999,29999]]
        row['failures']={str(p.relative_to(directory)):read(p) for p in directory.glob('*/*FAILURE.json')}
        row['validation']={}
        for arm in ['native','disabled']:
          metric=directory/arm/'validation/metrics_dreamsim.json'
          if metric.exists():row['validation'][arm]=read(metric)['aggregate']
        rows.append(row)
    baseline=Path('/scratch/qzf7nj/wriva/fsgr_research/20261028_wriva_original_components_v2')
    seed42=[r for r in read(baseline/'CHEAP_FULL_RESULTS.json')['rows'] if r['task']['arm'] in ['native','disabled']]
    report=dict(rows=rows,seed42_validation_comparison=seed42,reporting_test_scored=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),interpretation='Record observed trajectory divergence; parity probe cannot establish a full-training discrepancy cause.')
    (stage/'TRAINING_TRACE_COMPARISON.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',type=Path);a=p.parse_args();compare(a.stage)
