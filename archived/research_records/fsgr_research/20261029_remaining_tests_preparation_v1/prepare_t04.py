from pathlib import Path
import sys,json
repo=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf')
sys.path.insert(0,str(repo/'fsgr/scripts'))
import attention_followup as follow
import dropout_transport_study as transport
extras={'python/fsgr/research/gaussian_dropout.py':repo/'fsgr/fsgr/research/gaussian_dropout.py'}
for name in ['dropout_attention_study.py','dropout_attribution_study.py','submit_global_attention_ablation.py','run_global_attention_ablation.py']:
    extras['scripts/'+name]=repo/'fsgr/scripts'/name
stage=Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_t04_dropout_diagnostic_replication_v1')
plan=follow.prepare(repo,stage,arm_table=transport.ARMS,entry_script=repo/'fsgr/scripts/dropout_transport_study.py',extra_sources=extras,parent_stage=transport.PARENT,
    study_metadata=dict(phase='user_authorized_t04_diagnostic_replication',canary_steps=2201,arms_count=7,full_runs=21,
        validation_selected_experiment=False,fixed_dropout=dict(maximum=.1,warmup=1000,ramp=1000,compensation='none'),
        reference_controls=['native','disabled','attention_error_adc'],same_campus_not_independent_site=True,
        scientific_release='User explicitly requested remaining tests after learning the failed t02 screen. This is diagnostic replication, not positive confirmation. Original conditional stage remains unsubmitted and unchanged.',
        primary_questions=['Does the shifted-plus-dropout result transfer to t04?','Compare aligned, shifted, error-only, dropout-only, attention-only and repeated zero controls.'],
        confirmation_rule='All correctness canaries required, retain every seed/view/failure, no automatic method promotion or reporting-test scoring'))
follow.submit(plan)
print(json.dumps({'plan':str(plan),'status':'correctness_canaries_submitted'}))
