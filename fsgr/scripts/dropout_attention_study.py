"""Controlled attention-error guidance by Gaussian-opacity dropout interaction."""
import argparse
from pathlib import Path

import attention_followup as follow
from run_global_attention_ablation import read, write
from submit_global_attention_ablation import checked

ARMS = {
    "drop_zero": dict(weighted=False, density=0., beta=0., native=False, map_kind="attention", dropout=.0),
    "drop_zero_repeat": dict(weighted=False, density=0., beta=0., native=False, map_kind="attention", dropout=.0),
    "drop_only": dict(weighted=False, density=0., beta=0., native=False, map_kind="attention", dropout=.1),
    "attention_error_zero": dict(weighted=False, density=.25, beta=0., native=False, map_kind="attention", dropout=.0, priority_mode="attention_error"),
    "attention_error_drop": dict(weighted=False, density=.25, beta=0., native=False, map_kind="attention", dropout=.1, priority_mode="attention_error"),
}


def run(path, phase, index):
    import torch
    import nerfstudio.models.splatfacto as native
    from fsgr.research.gaussian_dropout import mask_opacities, scheduled_probability
    plan, _ = checked(path)
    task = plan["canary_tasks" if phase == "canary" else "tasks"][index]
    knobs = ARMS[task["arm"]]
    output = Path(task["case"]) / (("canary_" if phase == "canary" else "") + task["arm"])
    events = dict(active_training_renders=0, bypass_training_renders=0, evaluation_renders=0,
                  dropped=0, candidates=0, samples=[], full_probability_seen=False,
                  native_parameter_order_preserved=True, global_rng_unchanged=True,
                  compensation="none; kept opacity unchanged", reporting_test_scored=False)
    original_outputs, original_render = native.SplatfactoModel.get_outputs, native.rasterization
    active = {}

    def outputs(self, *args, **kwargs):
        previous = active.get("model")
        active["model"] = self
        try:
            return original_outputs(self, *args, **kwargs)
        finally:
            active["model"] = previous

    def render(*args, **kwargs):
        model = active.get("model")
        if model is None:
            raise RuntimeError("Rasterization called outside the declared model render")
        probability = scheduled_probability(model.step, maximum=knobs["dropout"])
        opacity = kwargs["opacities"]
        audit_rng = phase == "canary" or model.step in [1001, 1500, 2000, 29999]
        before = torch.cuda.get_rng_state().clone() if audit_rng else None
        masked, keep = mask_opacities(opacity, probability=probability,
                                     seed=task["seed"], step=model.step, training=model.training)
        if audit_rng and not torch.equal(before, torch.cuda.get_rng_state()):
            raise RuntimeError("Dropout consumed the native CUDA RNG")
        if keep is None:
            if masked is not opacity:
                raise RuntimeError("Zero-rate/evaluation dropout is not an exact bypass")
            events["bypass_training_renders" if model.training else "evaluation_renders"] += 1
        else:
            if len(opacity) != model.num_points or kwargs.get("packed") is not False:
                raise RuntimeError("Dropout requires the full native unpacked primitive order")
            n_drop = int((~keep).sum())
            events["active_training_renders"] += 1
            events["dropped"] += n_drop
            events["candidates"] += len(keep)
            events["full_probability_seen"] |= probability == knobs["dropout"]
            if model.step in [1001, 1500, 2000, 5000, 29999]:
                if not torch.equal(masked[keep], opacity[keep]) or torch.count_nonzero(masked[~keep]):
                    raise RuntimeError("Opacity mask is misaligned or incorrectly compensated")
                events["samples"].append(dict(step=model.step, probability=probability,
                    n=len(keep), dropped=n_drop, global_rng_unchanged=True))
            kwargs["opacities"] = masked
        result = original_render(*args, **kwargs)
        if model.training and result[2]["means2d"].shape[-2] != model.num_points:
            raise RuntimeError("Projected gradient indices no longer match Gaussian parameters")
        return result

    native.SplatfactoModel.get_outputs, native.rasterization = outputs, render
    follow.ARMS = ARMS
    try:
        follow.run(path, phase, index)
        if knobs["dropout"] and (not events["full_probability_seen"] or not events["active_training_renders"]):
            raise RuntimeError("Canary failed to exercise full scheduled dropout")
        if not knobs["dropout"] and events["active_training_renders"]:
            raise RuntimeError("Zero-rate control unexpectedly dropped primitives")
    finally:
        write(output / "DROPOUT_AUDIT.json", events)
        native.SplatfactoModel.get_outputs, native.rasterization = original_outputs, original_render


def verify(path):
    plan, _ = checked(path)
    for task in plan["canary_tasks"]:
        a = read(Path(task["case"]) / ("canary_" + task["arm"]) / "DROPOUT_AUDIT.json")
        if ARMS[task["arm"]]["dropout"]:
            if not a["full_probability_seen"] or not a["active_training_renders"]:
                raise RuntimeError("Dropout schedule not exercised")
        elif a["active_training_renders"]:
            raise RuntimeError("Zero-rate control not exact")
    follow.verify(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--submit", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--stage", type=Path, default=Path("/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_dropout_attention_v1"))
    p.add_argument("--plan", type=Path)
    p.add_argument("--phase", choices=["canary", "full", "verify", "collect"])
    p.add_argument("--task", type=int)
    args = p.parse_args()
    if args.prepare:
        args.plan = follow.prepare(args.repo.resolve(), args.stage, arm_table=ARMS,
            entry_script=Path(__file__),
            extra_sources={"python/fsgr/research/gaussian_dropout.py": args.repo / "fsgr/fsgr/research/gaussian_dropout.py",
                           "scripts/submit_global_attention_ablation.py": args.repo / "fsgr/scripts/submit_global_attention_ablation.py",
                           "scripts/run_global_attention_ablation.py": args.repo / "fsgr/scripts/run_global_attention_ablation.py"},
            study_metadata=dict(phase="opacity_dropout_attention_error_interaction", canary_steps=2201,
                original_model_source_changed=False,
                primary_questions=["Does training-only Gaussian dropout improve generalization?",
                    "Does attention-error guidance add benefit over dropout alone?"],
                arms_count=5, full_runs=15, validation_selected_experiment=True,
                fixed_dropout=dict(maximum=.1, warmup=1000, ramp=1000, compensation="none"),
                zero_repeat="Identical zero-rate recipe in a separate process for each seed; numerical variability control",
                reference_controls=["native", "disabled", "attention_error_adc"],
                attribution="Only compare combined method to both contemporaneous single-component controls",
                reproduction_claim=False))
    if args.submit:
        follow.submit(args.plan)
    elif args.phase in {"canary", "full"}:
        run(args.plan, args.phase, args.task)
    elif args.phase == "verify":
        verify(args.plan)
    elif args.phase == "collect":
        follow.collect(args.plan)
