"""Test whether genuine aligned attention adds value beyond error plus dropout."""
import argparse
from pathlib import Path

import attention_followup as follow
import dropout_attention_study as base

ARMS = {
    "error_drop": dict(weighted=False, density=.25, beta=0., native=False,
        map_kind="attention", dropout=.1, priority_mode="error_only"),
    "shifted_attention_error_drop": dict(weighted=False, density=.25, beta=0., native=False,
        map_kind="shuffled_attention", dropout=.1, priority_mode="attention_error"),
}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--submit",action="store_true")
    p.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument("--stage",type=Path,default=Path("/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_dropout_attribution_v1"))
    p.add_argument("--plan",type=Path)
    p.add_argument("--phase",choices=["canary","full","verify","collect"])
    p.add_argument("--task",type=int)
    args=p.parse_args()
    if args.prepare:
        repo=args.repo.resolve()
        extras={"python/fsgr/research/gaussian_dropout.py":repo/"fsgr/fsgr/research/gaussian_dropout.py"}
        for name in ["dropout_attention_study.py","submit_global_attention_ablation.py","run_global_attention_ablation.py"]:
            extras["scripts/"+name]=repo/"fsgr/scripts"/name
        args.plan=follow.prepare(repo,args.stage,arm_table=ARMS,entry_script=Path(__file__),extra_sources=extras,
            study_metadata=dict(phase="dropout_attention_attribution",canary_steps=2201,
                arms_count=2,full_runs=6,validation_selected_experiment=True,
                fixed_dropout=dict(maximum=.1,warmup=1000,ramp=1000,compensation="none"),
                reference_controls=["native","disabled","attention_error_adc"],
                joint_reference_stage="/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_dropout_attention_v1",
                primary_questions=["Does attention×error plus dropout beat current-error plus identical dropout?",
                    "Does aligned attention outperform a shifted attention map with identical dropout?"],
                confirmation_rule="Joint analysis waits for all15 original interaction fits and all6 attribution controls; no best-seed or partial-cohort promotion"))
    base.ARMS=ARMS
    if args.submit:follow.submit(args.plan)
    elif args.phase in {"canary","full"}:base.run(args.plan,args.phase,args.task)
    elif args.phase=="verify":base.verify(args.plan)
    elif args.phase=="collect":follow.collect(args.plan)
