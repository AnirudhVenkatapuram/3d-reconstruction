"""Locked t04 transport, released only if joint t02 validation supports it."""
import argparse
from pathlib import Path

import attention_followup as follow
import dropout_attention_study as base
from dropout_attribution_study import ARMS as CONTROLS

ARMS={**base.ARMS,**CONTROLS}
PARENT=Path("/scratch/qzf7nj/wriva/fsgr_research/20261028_t04_attention_transport_v1")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--submit",action="store_true")
    p.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument("--stage",type=Path,default=Path("/scratch/qzf7nj/wriva/fsgr_research/20261029_t04_dropout_locked_transport_v1"))
    p.add_argument("--plan",type=Path)
    p.add_argument("--phase",choices=["canary","full","verify","collect"])
    p.add_argument("--task",type=int)
    args=p.parse_args()
    if args.prepare:
        repo=args.repo.resolve();extras={"python/fsgr/research/gaussian_dropout.py":repo/"fsgr/fsgr/research/gaussian_dropout.py"}
        for name in ["dropout_attention_study.py","dropout_attribution_study.py","submit_global_attention_ablation.py","run_global_attention_ablation.py"]:
            extras["scripts/"+name]=repo/"fsgr/scripts"/name
        args.plan=follow.prepare(repo,args.stage,arm_table=ARMS,entry_script=Path(__file__),extra_sources=extras,parent_stage=PARENT,
            study_metadata=dict(phase="locked_t04_dropout_transport",canary_steps=2201,
                arms_count=7,full_runs=21,validation_selected_experiment=False,
                fixed_dropout=dict(maximum=.1,warmup=1000,ramp=1000,compensation="none"),
                reference_controls=["native","disabled","attention_error_adc"],
                primary_questions=["Does the locked t02 combined setting transfer beyond zero/repeat/single-component/error-only/shifted controls?"],
                uniform_control="Not an experimental arm; derived uniform cache is unused",
                template_control="Not an experimental arm; derived template cache is unused",
                same_campus_not_independent_site=True,
                scientific_release="Only after complete t02 interaction and attribution cohorts pass the declared validation screening rule; no tuning on t04",
                confirmation_rule="Keep every seed/view/failure; no automatic publication decision or method promotion"))
    base.ARMS=ARMS
    if args.submit:follow.submit(args.plan)
    elif args.phase in {"canary","full"}:base.run(args.plan,args.phase,args.task)
    elif args.phase=="verify":base.verify(args.plan)
    elif args.phase=="collect":follow.collect(args.plan)
