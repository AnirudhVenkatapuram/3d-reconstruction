"""Freeze, check and execute the bounded R3 joint-refinement pilot."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import shlex
import shutil
import statistics
import subprocess
import tempfile
import time
import traceback

ROOT = Path('/sfs/gpfs/tardis/home/qzf7nj/nerf')
ACTIVE = ROOT/'local_artifacts/fsgr_research/20261105_reliable_allocation_v1'
DEFAULT = ACTIVE/'r3/campaign_v1'
PYTHON = '/home/qzf7nj/.conda/envs/ns2/bin/python'
METRIC = '/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python'
ARMS = ['native', 'native_repeat', 'gate', 'gate_repeat', 'unbounded']
CANARIES = ['native', 'gate', 'unbounded']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False)+'\n')
        temporary = stream.name
    os.replace(temporary, path)


def checked(stage):
    plan, execution = read(stage/'PLAN.json'), read(stage/'execution.json')
    assert sha(stage/'PLAN.json') == execution['plan_sha256']
    for name, digest in plan['source_sha256'].items():
        assert sha(stage/'source'/name) == digest, name
    for name, digest in plan['input_sha256'].items():
        assert sha(name) == digest, name
    return plan, execution


def prepare(base, repo):
    if base.exists():
        raise RuntimeError('Preserve existing R3 campaign')
    assert read(ACTIVE/'r2/RESULTS.json')['decision'] == 'PASS_TO_R3_DESIGN'
    settings = read(ACTIVE/'r3/METHOD_SETTINGS_v1.json')
    assert sha(ACTIVE/'r3/METHOD_SPEC_v1.md') == settings['source_spec_sha256']
    assert settings['arms'] == ARMS and settings['correctness_probes'] == 6
    base.mkdir()
    for capture in ['t02', 't04']:
        parent = ROOT/f'local_artifacts/fsgr_research/20261101_{capture}_paired_growth_attribution_v1'
        old = read(parent/'PLAN.json')
        for name, digest in old['source_sha256'].items():
            assert sha(parent/'source'/name) == digest
        stage = base/capture
        stage.mkdir()
        stage = stage.resolve()
        source = stage/'source'
        shutil.copytree(parent/'source', source, ignore=shutil.ignore_patterns('__pycache__'))
        worker = source/'scripts/run_growth_fork_derived.py'
        text = worker.read_text()
        assert text.count('config.steps_per_save=1000') == 1
        text = text.replace('config.steps_per_save=1000', 'config.steps_per_save=1000000')
        needle = "rec=dict(step=m.step,operation=_name,before=before,selected=selected)"
        assert text.count(needle) == 1
        text = text.replace(needle, "rec=dict(step=m.step,operation=_name,before=before,selected=selected,proposal=bool(getattr(m,'_joint_preview',False)))")
        worker.write_text(text)
        shutil.copyfile(__file__, source/'scripts/joint_refinement_pilot.py')
        shutil.copyfile(repo/'fsgr/fsgr/research/joint_refinement.py', source/'python/fsgr/research/joint_refinement.py')
        for name in ['METHOD_SPEC_v1.md', 'METHOD_SETTINGS_v1.json']:
            shutil.copyfile(ACTIVE/'r3'/name, source/name)
        write(source/'JOINT_DERIVATION.json', dict(parent=str(parent),
            changes=['final-only checkpoint cadence', 'tag proposed operation journal entries',
                     'install joint gate only after full-state/first-forward verification'],
            native_model_optimizer_and_proposal_implementation_changed=False))
        (stage/'prefixes').symlink_to((parent/'prefixes').resolve(), target_is_directory=True)
        plan = copy.deepcopy(old)
        plan.update(stage=str(stage), arms={name:dict(native=True, density=0., dropout=0.,
                    quota=False, uniform=False, map='aligned', mode='error_only') for name in ARMS},
                    tasks=[dict(seed=s, arm=a) for s in [42, 43, 44] for a in ARMS],
                    canary_arms=CANARIES, canary_final_step=2200, full_final_step=29999,
                    full_fits=15, method=settings, objective='R3 fixed joint-refinement remedy pilot',
                    source_sha256={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()},
                    quality_based_stopping=False, teacher_used=False, reporting_test_scored=False,
                    shared_native_prelude=[0,1000], total_gpu_wall_hours_cap=36, global_gpu_concurrency=2)
        for seed in [42, 43, 44]:
            for folder in (['full', 'canary'] if seed == 42 else ['full']):
                spec = stage/folder/f'seed{seed}'/'spec.json'
                write(spec, dict(pack=plan['pack'], reporting_test_scored=False))
                plan['input_sha256'][str(spec)] = sha(spec)
            meta = read(stage/'prefixes'/f'seed{seed}'/'paired_prefix.json')
            plan['input_sha256'][str(stage/'prefixes'/f'seed{seed}'/'sidecar.pt')] = meta['sidecar_sha256']
            plan['input_sha256'][meta['checkpoint']] = meta['checkpoint_sha256']
        # Pin the actual installed native operators for the reference-only snapshot.
        for relative in ['gsplat/strategy/ops.py', 'gsplat/strategy/default.py', 'nerfstudio/models/splatfacto.py']:
            installed = Path('/home/qzf7nj/.conda/envs/ns2/lib/python3.11/site-packages')/relative
            plan['input_sha256'][str(installed)] = sha(installed)
        write(stage/'PLAN.json', plan)
        write(stage/'execution.json', dict(status='prepared', jobs={}, plan_sha256=sha(stage/'PLAN.json')))
        shell = '''#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1
export TORCH_CUDA_ARCH_LIST='8.0;8.6'
export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128
'''
        shell += 'export PYTHONPATH='+shlex.quote(str(source/'python'))+'\n'
        command = [PYTHON, str(source/'scripts/joint_refinement_pilot.py'), '--base', str(base.resolve()), '--stage', str(stage), '--phase']
        for phase in ['canary', 'full']:
            (stage/f'{phase}.sh').write_text(shell+shlex.join(command+[phase, '--task'])+' "$SLURM_ARRAY_TASK_ID"\n')
        for phase in ['verify', 'collect']:
            (stage/f'{phase}.sh').write_text(shell+shlex.join(command+[phase])+'\n')
    write(base/'DECLARATION.json', dict(settings=settings, scientific_fits=30, canaries=6,
        child_plan_sha256={c:sha(base/c/'PLAN.json') for c in ['t02', 't04']},
        scientific_gates='Parent PLAN.md and frozen METHOD_SPEC_v1.md; no changes after quality outcomes'))


def launch(stage, phase, array=None, dependency=None):
    gpu = phase in ['canary', 'full']
    command = ['sbatch', '--parsable', '--account=ml_at_uva', '--partition='+('gpu' if gpu else 'standard'),
               '--cpus-per-task='+('4' if gpu else '2'), '--mem='+('32G' if gpu else '12G'),
               '--time='+('01:00:00' if phase == 'full' else '00:20:00'),
               '--job-name=joint_refinement_'+phase, '--output='+str(stage/f'{phase}_%A_%a.out'),
               '--error='+str(stage/f'{phase}_%A_%a.err')]
    if gpu:
        command += ['--constraint=a6000', '--gres=gpu:1']
    if array:
        command += ['--array='+array]
    if dependency:
        command += ['--dependency='+dependency, '--kill-on-invalid-dep=yes']
    command += [str(stage/f'{phase}.sh')]
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    return dict(job_id=result.stdout.strip().split(';')[0], command=command)


def submit(base):
    ids = []
    for capture in ['t02', 't04']:
        stage = (base/capture).resolve()
        _, execution = checked(stage)
        if execution['jobs']:
            raise RuntimeError('Already submitted')
        execution['jobs']['canary'] = launch(stage, 'canary', '0-2%1')
        ids.append(execution['jobs']['canary']['job_id'])
        execution['status'] = 'correctness_canaries_submitted_no_quality_scoring'
        write(stage/'execution.json', execution)
    stage = (base/'t02').resolve()
    _, execution = checked(stage)
    execution['jobs']['verify'] = launch(stage, 'verify', dependency='afterany:'+':'.join(ids))
    write(stage/'execution.json', execution)
    print(json.dumps(dict(canary_arrays=ids, global_gate=execution['jobs']['verify']['job_id'])))


def worker(stage, phase, index):
    start = time.monotonic()
    plan, _ = checked(stage)
    task = dict(seed=42, arm=CANARIES[index]) if phase == 'canary' else plan['tasks'][index]
    seed, arm = task['seed'], task['arm']
    final = 2200 if phase == 'canary' else 29999
    out = stage/phase/f'seed{seed}'/arm
    import torch
    from nerfstudio.engine.trainer import Trainer
    from fsgr.research.joint_refinement import JointRefinementGate, preview
    from fsgr.research.paired_state import rng_state, state_digest
    original_iteration = Trainer.train_iteration
    holder = {}
    def iteration(trainer, step):
        if not holder:
            assert step == 1001 and (out/'first_forward_verified.json').exists()
            model, dm = trainer.pipeline.model, trainer.pipeline.datamanager
            assert type(model).__name__ == 'SplatfactoModel' and type(model.strategy).__name__ == 'DefaultStrategy'
            holder['installed'] = True
            if phase == 'canary' or arm in ['gate', 'gate_repeat', 'unbounded']:
                threshold = plan['method']['threshold'] if arm in ['gate', 'gate_repeat'] else float('inf')
                holder['gate'] = JointRefinementGate(model, dm, out, threshold, prove=phase == 'canary').install()
            if phase == 'canary':
                original_outputs = model.get_outputs
                def outputs(camera):
                    value = original_outputs(camera)
                    if 'preview_proof' not in holder:
                        queue = list(dm.train_unseen_cameras)
                        old_rng, old_info, old_step = state_digest(rng_state()), model.info, model.step
                        rendered = preview(model, camera)
                        assert torch.allclose(rendered, value['rgb'].detach(), atol=1e-6, rtol=1e-5)
                        assert model.training and model.info is old_info and model.step == old_step
                        assert list(dm.train_unseen_cameras) == queue and state_digest(rng_state()) == old_rng
                        holder['preview_proof'] = dict(native_rgb_match=True,
                            maximum_rgb_difference=float((rendered-value['rgb'].detach()).abs().max()),
                            queue_rng_info_step_training_preserved=True)
                    return value
                model.get_outputs = outputs
        return original_iteration(trainer, step)
    Trainer.train_iteration = iteration
    specification = importlib.util.spec_from_file_location('frozen_joint_worker', stage/'source/scripts/run_growth_fork_derived.py')
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    try:
        assert module.worker(stage, seed, arm, final) == out
        gate = holder.get('gate')
        if phase == 'canary':
            assert gate and gate.proof and holder['preview_proof'] and gate.pending is None
        events = gate.events if gate else []
        assert all(e['accepted'] or e['before'] == e['after'] for e in events)
        if arm in ['gate', 'gate_repeat']:
            assert all(e['maximum_ratio'] <= .25 for e in events if e['accepted'])
        else:
            assert all(e['accepted'] for e in events)
        write(out/'JOINT_AUDIT.json', dict(status='passed', phase=phase, seed=seed, arm=arm,
            final_step=final, events=len(events), accepted=sum(e['accepted'] for e in events),
            rejected=sum(not e['accepted'] for e in events),
            rollback_and_identity=gate.proof if gate else None, preview_proof=holder.get('preview_proof'),
            native_model=True, teacher=False, reporting_test_scored=False,
            wall_seconds_including_startup_and_previews=time.monotonic()-start,
            peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),
            previous_native_prelude_reused=True, proposed_operation_journal_not_committed_history=True))
        if phase == 'full':
            subprocess.run([PYTHON, str(stage/'source/scripts/validate_depth_control.py'), str(out.parent), arm], check=True)
            subprocess.run([METRIC, str(stage/'source/scripts/paper1_v2_dreamsim.py'), '--evaluation', str(out/'validation')], check=True)
            write(out/'TASK_COMPLETE.json', dict(status='complete', task=task,
                total_seconds_including_evaluation=time.monotonic()-start,
                reporting_test_scored=False))
    except BaseException as error:
        write(stage/f'JOINT_FAILURE_{phase}_{index}.json', dict(task=task,
            error=repr(error), traceback=traceback.format_exc(), automatic_retry=False))
        raise


def verify(base):
    # One global gate; neither capture starts full fits before all six checks pass.
    proofs = []
    try:
        for capture in ['t02', 't04']:
            stage = (base/capture).resolve()
            checked(stage)
            for arm in CANARIES:
                out = stage/'canary/seed42'/arm
                audit = read(out/'JOINT_AUDIT.json')
                native = read(out/'PAIRED_AUDIT.json')
                assert audit['status'] == 'passed' and audit['final_step'] == 2200
                assert audit['rollback_and_identity']['native_operation_identity']
                assert audit['preview_proof']['native_rgb_match'] and native['full_state_verified']
                assert native['actual_model_class'] == 'nerfstudio.models.splatfacto.SplatfactoModel'
                assert not (out/'validation').exists() and audit['events'] > 0
                proofs.append(dict(capture=capture, arm=arm, audit_sha256=sha(out/'JOINT_AUDIT.json')))
    except BaseException as error:
        write(base/'CORRECTNESS_GAP.json', dict(status='INCOMPLETE_INFRASTRUCTURE', error=repr(error),
            full_fits_released=False, no_additional_probe_capacity=True))
        raise
    if (base/'CORRECTNESS_PASSED.json').exists():
        raise RuntimeError('Do not release full fits twice')
    write(base/'CORRECTNESS_PASSED.json', dict(proofs=proofs, quality_used=False))
    jobs = []
    for capture in ['t02', 't04']:
        stage = (base/capture).resolve()
        _, execution = checked(stage)
        assert 'full' not in execution['jobs']
        execution['jobs']['full'] = launch(stage, 'full', '0-14%1')
        jobs.append(execution['jobs']['full']['job_id'])
        execution['status'] = 'all_six_checks_passed_full_fits_released'
        write(stage/'execution.json', execution)
    stage = (base/'t02').resolve()
    _, execution = checked(stage)
    execution['jobs']['collect'] = launch(stage, 'collect', dependency='afterany:'+':'.join(jobs))
    write(stage/'execution.json', execution)


def collect(base):
    rows = []
    for capture in ['t02', 't04']:
        stage = (base/capture).resolve()
        plan, _ = checked(stage)
        for task in plan['tasks']:
            out = stage/'full'/f"seed{task['seed']}"/task['arm']
            row = dict(capture=capture, **task, directory=str(out), status='incomplete')
            try:
                done = read(out/'TASK_COMPLETE.json')
                audit = read(out/'JOINT_AUDIT.json')
                native = read(out/'PAIRED_AUDIT.json')
                metric = read(out/'validation/metrics_dreamsim.json')
                assert done['status'] == 'complete' and audit['status'] == native['status'] == 'passed'
                assert audit['final_step'] == native['final_step'] == metric['step'] == 29999
                assert not metric['reporting_test_scored'] and native['full_state_verified']
                images = metric['per_image']
                values = sorted([r['dreamsim'] for r in images], reverse=True)
                tail = statistics.mean(values[:max(1, math.ceil(.2*len(values)))])
                row.update(status='complete', audit=audit, native=native, metrics=metric,
                           tail_dreamsim=tail, seconds=audit['wall_seconds_including_startup_and_previews'],
                           final_gaussians=native['final_gaussians'])
            except Exception as error:
                row['error'] = repr(error)
            rows.append(row)
    assert len(rows) == 30
    cases = []
    if all(r['status'] == 'complete' for r in rows):
        for capture in ['t02', 't04']:
            for seed in [42, 43, 44]:
                matched = {r['arm']:r for r in rows if r['capture'] == capture and r['seed'] == seed}
                # All arms must be scored on exactly the same canonical targets.
                signatures = [[(im['image_stem'], im['ground_truth_sha256']) for im in r['metrics']['per_image']] for r in matched.values()]
                assert all(sorted(x) == sorted(signatures[0]) for x in signatures)
                measures = {}
                for label, arms in [('native', ['native', 'native_repeat']), ('gate', ['gate', 'gate_repeat']), ('unbounded', ['unbounded'])]:
                    measures[label] = dict(tail=statistics.mean(matched[a]['tail_dreamsim'] for a in arms),
                        mean=statistics.mean(matched[a]['metrics']['aggregate']['dreamsim'] for a in arms),
                        seconds=statistics.mean(matched[a]['seconds'] for a in arms),
                        count=statistics.mean(matched[a]['final_gaussians'] for a in arms))
                cases.append(dict(capture=capture, seed=seed, **measures))
        average = lambda label, measure, items=cases: statistics.mean(c[label][measure] for c in items)
        captures = {cap:[c for c in cases if c['capture'] == cap] for cap in ['t02', 't04']}
        checks = dict(tail_five_percent=average('gate', 'tail') <= .95*average('native', 'tail'),
            both_capture_tails_improve=all(average('gate', 'tail', v) < average('native', 'tail', v) for v in captures.values()),
            at_least_four_cases=sum(c['gate']['tail'] < c['native']['tail'] for c in cases) >= 4,
            mean_margin=average('gate', 'mean')-average('native', 'mean') <= .005,
            capture_mean_margins=all(average('gate', 'mean', v)-average('native', 'mean', v) <= .01 for v in captures.values()),
            runtime=average('gate', 'seconds') <= 1.10*average('native', 'seconds'),
            population=average('gate', 'count') <= 1.10*average('native', 'count'),
            removing_gate_weakens_benefit=average('gate', 'tail') < average('unbounded', 'tail'))
        decision = 'PASS_TO_R4_DESIGN' if all(checks.values()) else 'NO_GO'
    else:
        checks, decision = {}, 'INCOMPLETE_INFRASTRUCTURE'
    write(base/'RESULTS.json', dict(rows=rows, cases=cases, checks=checks, decision=decision,
        reporting_test_scored=False, automatic_further_training=False, main_conference_ready=False))
    lines = ['# R3 fixed joint-refinement pilot', '', 'Decision: '+decision, '',
             '| Capture | Seed | Native tail | Gate tail | Unbounded tail |',
             '|---|---:|---:|---:|---:|']
    for c in cases:
        lines.append(f"| {c['capture']} | {c['seed']} | {c['native']['tail']:.6f} | {c['gate']['tail']:.6f} | {c['unbounded']['tail']:.6f} |")
    lines += ['', 'Checks: '+json.dumps(checks), '', 'No automatic confirmation; no setting/seed replacement.']
    (base/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=DEFAULT)
    parser.add_argument('--stage', type=Path)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--phase', choices=['canary', 'full', 'verify', 'collect'])
    parser.add_argument('--task', type=int)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.base, args.repo)
    if args.submit:
        submit(args.base)
    if args.phase in ['canary', 'full']:
        worker(args.stage, args.phase, args.task)
    elif args.phase == 'verify':
        verify(args.base)
    elif args.phase == 'collect':
        collect(args.base)
