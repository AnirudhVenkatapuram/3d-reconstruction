import itertools, json, os, sys
from pathlib import Path
import torch
from intervention import POLICIES
R=Path(__file__).resolve().parent
ROOT=Path('/scratch/qzf7nj/wriva/fsgr_research/20261110_attention_explanation_v1/probes')
rows=[]; failures=[]; parity=[]
for arm in ('C00','C11'):
    snapshots={}
    for policy in POLICIES:
        out=ROOT/(arm+'_'+policy)
        try:
            receipt=json.loads((out/'PROBE_RECEIPT.json').read_text())
            if receipt['status']!='PASS_TRAINER_EVENT_ONLY':raise RuntimeError('worker failed')
            events=[json.loads(x) for x in (out/'intervention_events.jsonl').read_text().splitlines()]
            event=next(x for x in events if x['step']==1100)
            if policy!='aligned' and event['options'][policy]['candidate_difference_from_aligned']<=0:
                raise RuntimeError('no actual gradient-candidate manipulation')
            snapshots[policy]=torch.load(out/'first_step.pt',weights_only=True)
            rows.append({'arm':arm,'policy':policy,'event':event})
        except Exception as e: failures.append({'arm':arm,'policy':policy,'error':repr(e)})
    for left,right in itertools.combinations(snapshots,2):
        for key in snapshots[left]:
            for kind in ('parameter','gradient'):
                a=snapshots[left][key][kind].double();b=snapshots[right][key][kind].double()
                maximum=float((a-b).abs().max());mean=float((a-b).abs().mean())
                record={'arm':arm,'left':left,'right':right,'tensor':key,'kind':kind,
                        'max_abs_diff':maximum,'mean_abs_diff':mean}
                parity.append(record)
                if not torch.isfinite(a).all() or not torch.isfinite(b).all() or maximum>=1e-4:
                    failures.append(record)
result={'status':'PASS_SCOPED_PROBE' if len(rows)==8 and not failures else 'FAIL_OR_GAP',
        'events':rows,'parity':parity,'failures':failures,'slurm_job':os.environ.get('SLURM_JOB_ID'),
        'limits':'No full-fit or independent-scene release. Not evidence of attention uselessness.'}
with (R/'PROBE_AUDIT.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
print(result['status'],len(rows),'of 8')
