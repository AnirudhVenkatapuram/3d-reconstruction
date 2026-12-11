"""Three sequential601-step trainings on one A6000; native/native trajectory control."""
from pathlib import Path
import hashlib,json,subprocess,sys

PYTHON='/home/qzf7nj/.conda/envs/ns2/bin/python'
def read(p):return json.loads(Path(p).read_text())
def main(root):
    stage=root.parent;rows=[]
    for label,arm in [('native_a','native'),('native_b','native'),('disabled','disabled')]:
        case=root/'cases'/label
        subprocess.run([PYTHON,str(stage/'source/scripts/run_baseline_seed_adapter.py'),'--run-dir',str(case),'--arm',arm,'--canary'],check=True)
        output=case/('canary_'+arm)
        rows.append(dict(label=label,arm=arm,trace=[json.loads(line) for line in (output/'training_trace.jsonl').read_text().splitlines()],initial=read(output/'initial_state_audit.json'),audit=read(output/'component_audit.json')))
    comparisons={}
    for other in rows[1:]:
        base=rows[0];result=dict(initial_states_equal=base['initial']==other['initial'],native_final_count=base['audit']['final_gaussians'],other_final_count=other['audit']['final_gaussians'],native_refinement=base['audit']['statistics']['refinement_events'],other_refinement=other['audit']['statistics']['refinement_events'])
        for key in ['camera_index','loss','count']:
            mismatch=[dict(step=a['step'],native_a=a[key],other=b[key]) for a,b in zip(base['trace'],other['trace']) if a[key]!=b[key]]
            result['first_'+key+'_difference']=mismatch[0] if mismatch else None
        comparisons[other['label']]=result
    report=dict(status='complete',same_allocated_gpu=True,iterations=601,seed=43,protocol='reconstruction',comparisons=comparisons,reporting_test_scored=False,validation_scored=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),interpretation='Native/native is an implementation-identical training repeat. Results test whether first-ADC trajectory divergence occurs without a subclass change; this does not identify the cause of the seed42 full30k validation discrepancy.')
    (root/'NATIVE_REPEAT_CONTROL.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
