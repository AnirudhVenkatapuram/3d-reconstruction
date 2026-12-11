"""Test attention-based growth redistribution without extra growth per event."""
import argparse
from pathlib import Path
import types

import attention_followup as follow
from run_global_attention_ablation import read, write
from submit_global_attention_ablation import checked

ARMS = {
    "quota_uniform": dict(weighted=False, density=.25, beta=0., native=False, map_kind="uniform", quota_strength=.25, quota_uniform=True),
    "quota_attention": dict(weighted=False, density=.25, beta=0., native=False, map_kind="attention", quota_strength=.25),
    "quota_shifted": dict(weighted=False, density=.25, beta=0., native=False, map_kind="shuffled_attention", quota_strength=.25),
    "quota_attention_l05": dict(weighted=False, density=.5, beta=0., native=False, map_kind="attention", quota_strength=.5),
    "quota_error": dict(weighted=False, density=.25, beta=0., native=False, map_kind="attention", quota_strength=.25, priority_mode="error_only"),
    "quota_attention_error": dict(weighted=False, density=.25, beta=0., native=False, map_kind="attention", quota_strength=.25, priority_mode="attention_error"),
}


def run(path, phase, index):
    import fsgr.model as model_module
    from fsgr.research.quota_allocation import apply_growth
    plan, _ = checked(path)
    task = plan["canary_tasks" if phase == "canary" else "tasks"][index]
    knobs = ARMS[task["arm"]]
    events = []
    original = model_module.make_feature_steered_strategy

    def factory(**kwargs):
        strategy = original(**kwargs)

        def grow(self, params, optimizers, state, step):
            return apply_growth(self, params, optimizers, state, step,
                                strength=knobs["quota_strength"], uniform=knobs.get("quota_uniform", False), events=events)
        strategy._grow_gs = types.MethodType(grow, strategy)
        return strategy

    model_module.make_feature_steered_strategy = factory
    follow.ARMS = ARMS
    output = Path(task["case"]) / (("canary_" if phase == "canary" else "") + task["arm"])
    try:
        follow.run(path, phase, index)
        if not events or not any(e["step"] == 600 for e in events):
            raise RuntimeError("Allocation experiment did not exercise native refinement")
        if phase == "canary" and max(e["step"] for e in events) < 4000:
            raise RuntimeError("Quota canary must reach gradient-only refinement after the native screen-size phase")
        if phase == "canary" and not knobs.get("quota_uniform") and not any(
                e["step"] >= 4000 and (e["changed_duplicate"] or e["changed_split"]) for e in events):
            raise RuntimeError("Nonuniform quota guide did not exercise allocation changes in the gradient-only phase")
        if knobs.get("quota_uniform") and any(e["changed_duplicate"] or e["changed_split"] for e in events):
            raise RuntimeError("Uniform guide changed native current-state selections")
    finally:
        write(output / "QUOTA_AUDIT.json", dict(events=events,
              native_current_state_counts_preserved=all(e["matches_native_current_state_counts"] for e in events),
              uniform_per_gaussian=knobs.get("quota_uniform", False),
              no_cross_run_final_population_matching_claim=True))
        model_module.make_feature_steered_strategy = original


def verify(path):
    plan, _ = checked(path)
    for task in plan["canary_tasks"]:
        audit = read(Path(task["case"]) / ("canary_" + task["arm"]) / "QUOTA_AUDIT.json")
        if not audit["events"] or not audit["native_current_state_counts_preserved"]:
            raise RuntimeError("Quota canary failed native-count preservation")
        if max(e["step"] for e in audit["events"]) < 4000:
            raise RuntimeError("Quota canary did not reach gradient-only refinement")
        if task["arm"] == "quota_uniform" and any(e["changed_duplicate"] or e["changed_split"] for e in audit["events"]):
            raise RuntimeError("Uniform quota canary changed native selections")
    follow.verify(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--submit", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--stage", type=Path, default=Path("/scratch/qzf7nj/wriva/fsgr_research/20261028_t02_quota_attention_v2"))
    p.add_argument("--plan", type=Path)
    p.add_argument("--phase", choices=["canary", "full", "verify", "collect"])
    p.add_argument("--task", type=int)
    args = p.parse_args()
    if args.prepare:
        args.plan = follow.prepare(args.repo.resolve(), args.stage, arm_table=ARMS,
            entry_script=Path(__file__),
            extra_sources={"python/fsgr/research/quota_allocation.py": args.repo / "fsgr/fsgr/research/quota_allocation.py",
                           "scripts/submit_global_attention_ablation.py": args.repo / "fsgr/scripts/submit_global_attention_ablation.py",
                           "scripts/run_global_attention_ablation.py": args.repo / "fsgr/scripts/run_global_attention_ablation.py"},
            study_metadata=dict(phase="native_current_state_growth_quota", original_model_source_changed=False,
                canary_steps=5001,
                canary_reason="Reach gradient-only growth after4000; first600 refinement is dominated by mandatory screen-size splits",
                architecture_change="Rank growth locations while preserving native current-state clone/split counts and mandatory screen-size splits",
                primary_questions=["Does guidance improve allocation without increasing each refinement's native current-state candidate counts?"],
                uniform_control="Uniform per-Gaussian priority reproduces native current-state masks, including out-of-frame centers",
                reference_controls=["native", "disabled", "attention_adc", "error_adc", "attention_error_adc"],
                no_exact_cross_run_population_matching=True))
    if args.submit:
        follow.submit(args.plan)
    elif args.phase in {"canary", "full"}:
        run(args.plan, args.phase, args.task)
    elif args.phase == "verify":
        verify(args.plan)
    elif args.phase == "collect":
        follow.collect(args.plan)
