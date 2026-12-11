"""Read-only R3 result verification and terminal evidence assets (no new fits)."""
from pathlib import Path
import argparse
import csv
import datetime
import hashlib
import json
import math
import shutil
import statistics
import subprocess

import numpy as np
from PIL import Image

ARMS = ['native', 'native_repeat', 'gate', 'gate_repeat', 'unbounded']
MEASURES = ['dreamsim', 'psnr', 'ssim', 'lpips']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), (a, b)


def main(active, output):
    output.mkdir(parents=True, exist_ok=True)
    (output/'AUDIT_STARTED').open('x').close()
    base = active/'r3/campaign_v1'
    evidence, cache = {}, {}
    def sha(path):
        path = Path(path).resolve()
        if str(path) not in cache:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8*1024*1024), b''):
                    digest.update(block)
            cache[str(path)] = digest.hexdigest()
        evidence[str(path)] = cache[str(path)]
        return cache[str(path)]
    original = read(base/'RESULTS.json')
    sha(base/'RESULTS.json')
    declaration = read(base/'DECLARATION.json')
    sha(base/'DECLARATION.json')
    method = read(active/'r3/METHOD_SETTINGS_v1.json')
    assert sha(active/'r3/METHOD_SPEC_v1.md') == method['source_spec_sha256']
    assert method == declaration['settings'] and method['threshold'] == .25
    for path in [Path(__file__), active/'r2/RESULTS.json', active/'r2/COMPLETION.json',
                 active/'r3/METHOD_SETTINGS_v1.json', base/'CORRECTNESS_PASSED.json',
                 base/'CORRECTNESS_RELEASE_RECEIPT.json', base/'EXPOSURE_LEDGER.json']:
        sha(path)
    images_dir = output/'images'
    images_dir.mkdir()
    rows, per_view, cases, event_summaries, paths = [], [], [], [], {}
    counts = dict(source_checks=0, input_checks=0, first_forward_checks=0,
                  PNG_hash_checks=0, canonical_GT_pixel_checks=0, checkpoint_hashes=0,
                  ancestry_checks=0, trace_rows=0, gate_event_checks=0)
    source_images = {}
    plots_data = {}
    for capture in ['t02', 't04']:
        stage = base/capture
        plan, execution = read(stage/'PLAN.json'), read(stage/'execution.json')
        assert sha(stage/'PLAN.json') == execution['plan_sha256'] == declaration['child_plan_sha256'][capture]
        assert plan['method'] == method and len(plan['tasks']) == 15
        for name, expected in plan['source_sha256'].items():
            assert sha(stage/'source'/name) == expected, name
            counts['source_checks'] += 1
        for name, expected in plan['input_sha256'].items():
            assert sha(name) == expected, name
            counts['input_checks'] += 1
        pack = Path(plan['pack'])
        transforms = read(pack/'transforms.json')
        sha(pack/'transforms.json')
        exposure = {split:{Path(x).stem for x in transforms[split+'_filenames']} for split in ['train', 'val', 'test']}
        assert not (exposure['train'] & exposure['val'] or exposure['train'] & exposure['test'] or exposure['val'] & exposure['test'])
        assert exposure['train'] == set(plan['training_stems']) and not plan['teacher_used']
        sources = {Path(x).stem:pack/x for x in transforms['val_filenames']}
        for seed in [42, 43, 44]:
            prefix = read(stage/'prefixes'/f'seed{seed}'/'paired_prefix.json')
            assert sha(prefix['checkpoint']) == prefix['checkpoint_sha256']
            assert sha(stage/'prefixes'/f'seed{seed}'/'sidecar.pt') == prefix['sidecar_sha256']
            group, traces, targets = {}, {}, {}
            for arm in ARMS:
                directory = stage/'full'/f'seed{seed}'/arm
                print('Auditing', capture, seed, arm, flush=True)
                native = read(directory/'PAIRED_AUDIT.json')
                audit = read(directory/'JOINT_AUDIT.json')
                done = read(directory/'TASK_COMPLETE.json')
                proof = read(directory/'first_forward_verified.json')
                completion = read(directory/'training_complete.json')
                metric = read(directory/'validation/metrics_dreamsim.json')
                for name in ['PAIRED_AUDIT.json', 'JOINT_AUDIT.json', 'TASK_COMPLETE.json',
                             'first_forward_verified.json', 'training_complete.json',
                             'validation/metrics.json', 'validation/metrics_dreamsim.json']:
                    sha(directory/name)
                assert native['status'] == audit['status'] == 'passed' and done['status'] == 'complete'
                assert native['final_step'] == audit['final_step'] == metric['step'] == 29999
                assert native['gpu'] == 'NVIDIA RTX A6000' and native['full_state_verified']
                assert native['actual_model_class'] == 'nerfstudio.models.splatfacto.SplatfactoModel'
                assert native['knobs']['native'] and native['knobs']['density'] == native['knobs']['dropout'] == 0
                assert proof['first_forward'] == prefix['first_forward']
                assert proof['component_digests'] == prefix['component_digests'] and proof['first_forward_before_intervention']
                counts['first_forward_checks'] += 1
                assert not metric['reporting_test_scored'] and not audit['reporting_test_scored'] and not audit['teacher']
                assert metric['split'] == 'validation' and metric['num_images'] == len(sources)
                assert {im['image_stem'] for im in metric['per_image']} == exposure['val']
                assert sha(completion['config']) == completion['config_sha256']
                assert 'background_color: black' in Path(completion['config']).read_text()
                sha(metric['checkpoint']); counts['checkpoint_hashes'] += 1
                trace_path = directory/'training_trace.jsonl'
                sha(trace_path)
                trace = [json.loads(line) for line in trace_path.read_text().splitlines()]
                assert [x['step'] for x in trace] == list(range(1001, 30000))
                assert all(math.isfinite(x['loss']) and 0 < x['count'] <= 5000000 for x in trace)
                assert all(x['stem'] in exposure['train'] for x in trace)
                assert trace[-1]['count'] == native['final_gaussians']
                counts['trace_rows'] += len(trace)
                traces[arm] = trace
                with np.load(directory/'final_prefix_ancestry.npz') as archive:
                    ancestry = archive['prefix_ancestor']
                    assert len(ancestry) == native['final_gaussians'] and ancestry.min() >= 0
                    assert ancestry.max() < trace[0]['count']
                sha(directory/'final_prefix_ancestry.npz'); counts['ancestry_checks'] += 1
                events = []
                event_path = directory/'joint_refinement_events.jsonl'
                if arm in ['gate', 'gate_repeat', 'unbounded']:
                    sha(event_path)
                    events = [json.loads(line) for line in event_path.read_text().splitlines()]
                    for event in events:
                        index = event['step']-1001
                        assert 0 <= index < len(trace)-1
                        assert trace[index]['count'] == event['before']
                        assert trace[index+1]['count'] == event['after']
                        assert len(event['anchors']) == 2 and len(set(event['anchors'])) == 2
                        assert event['anchors'][0] == (37*(event['step']//100)) % len(exposure['train'])
                        assert all(0 <= i < len(exposure['train']) for i in event['anchors'])
                        ratios = [d/max(e, 1e-6) for e,d in zip(event['errors'], event['changes'])]
                        assert all(math.isfinite(x) and x >= 0 for x in ratios)
                        for a,b in zip(ratios, event['ratios']): close(a,b)
                        close(max(ratios), event['maximum_ratio'])
                        should_accept = max(ratios) <= .25 if arm != 'unbounded' else True
                        assert event['accepted'] == should_accept
                        assert event['threshold'] == (.25 if arm != 'unbounded' else None)
                        assert event['proposed'] == event['before']+event['proposed_duplicate']+event['proposed_split']-event['proposed_remove']
                        assert event['after'] == (event['proposed'] if should_accept else event['before'])
                        assert max(event['before'], event['proposed'], event['after']) <= 5000000
                    counts['gate_event_checks'] += len(events)
                assert audit['events'] == len(events)
                assert audit['accepted'] == sum(e['accepted'] for e in events)
                assert audit['rejected'] == sum(not e['accepted'] for e in events)
                imrows = metric['per_image']
                local_paths = {}
                for image in imrows:
                    stem = image['image_stem']
                    gt, pred = (directory/'validation/pairs'/f'{part}_{stem}.png' for part in ['gt', 'pred'])
                    assert sha(gt) == image['ground_truth_sha256']
                    assert sha(pred) == image['prediction_sha256']
                    assert sha(sources[stem]) == image['source_sha256']
                    counts['PNG_hash_checks'] += 2
                    key = str(sources[stem].resolve())
                    if key not in source_images:
                        source_images[key] = np.asarray(Image.open(sources[stem]).convert('RGB'))
                    canonical = source_images[key]
                    assert np.array_equal(np.asarray(Image.open(gt).convert('RGB')), canonical)
                    assert Image.open(pred).size == (canonical.shape[1], canonical.shape[0])
                    counts['canonical_GT_pixel_checks'] += 1
                    gt_relative = f'images/{capture}_gt_{stem}.png'
                    pred_relative = f'images/{capture}_s{seed}_{arm}_{stem}.png'
                    if not (output/gt_relative).exists(): shutil.copyfile(gt, output/gt_relative)
                    shutil.copyfile(pred, output/pred_relative)
                    local_paths[stem] = dict(gt=gt_relative, pred=pred_relative)
                    assert all(math.isfinite(image[m]) for m in MEASURES)
                    per_view.append(dict(capture=capture, seed=seed, arm=arm, image_stem=stem,
                                         **{m:image[m] for m in MEASURES}))
                paths[capture,seed,arm] = local_paths
                targets[arm] = sorted((im['image_stem'], im['ground_truth_sha256']) for im in imrows)
                for measure in MEASURES:
                    close(metric['aggregate'][measure], statistics.mean(im[measure] for im in imrows))
                n_tail = max(1, math.ceil(len(imrows)/5))
                tail_images = sorted(imrows, key=lambda x:x['dreamsim'], reverse=True)[:n_tail]
                tail = statistics.mean(im['dreamsim'] for im in tail_images)
                row = dict(capture=capture, seed=seed, arm=arm, status='complete', directory=str(directory),
                    tail_dreamsim=tail, **{m:metric['aggregate'][m] for m in MEASURES},
                    final_gaussians=native['final_gaussians'],
                    seconds=audit['wall_seconds_including_startup_and_previews'],
                    native_training_seconds=completion['training_seconds'],
                    peak_memory_bytes=audit['peak_cuda_memory_bytes'],
                    accepted=audit['accepted'], rejected=audit['rejected'],
                    tail_views=[x['image_stem'] for x in tail_images])
                frozen = next(r for r in original['rows'] if (r['capture'], r['seed'], r['arm']) == (capture,seed,arm))
                assert frozen['metrics'] == metric and frozen['audit'] == audit and frozen['native'] == native
                close(tail, frozen['tail_dreamsim']); close(row['seconds'], frozen['seconds'])
                assert row['final_gaussians'] == frozen['final_gaussians']
                group[arm] = row; rows.append(row)
                if events:
                    event_summaries.append(dict(capture=capture, seed=seed, arm=arm,
                        events=len(events), accepted=row['accepted'], rejected=row['rejected'],
                        ratio_min=min(e['maximum_ratio'] for e in events),
                        ratio_median=statistics.median(e['maximum_ratio'] for e in events),
                        ratio_max=max(e['maximum_ratio'] for e in events)))
            assert all(targets[a] == targets['native'] for a in ARMS)
            assert all([x['stem'] for x in traces[a]] == [x['stem'] for x in traces['native']] for a in ARMS)
            result = dict(capture=capture, seed=seed)
            for label, arms in [('native', ['native', 'native_repeat']), ('gate', ['gate', 'gate_repeat']), ('unbounded', ['unbounded'])]:
                result[label] = {m:statistics.mean(group[a][m] for a in arms) for m in
                    ['tail_dreamsim', 'dreamsim', 'psnr', 'ssim', 'lpips', 'seconds', 'final_gaussians', 'peak_memory_bytes']}
            result['pair_disagreement'] = {}
            for label, a, b in [('native', 'native', 'native_repeat'), ('gate', 'gate', 'gate_repeat')]:
                loss_difference = np.array([x['loss']-y['loss'] for x,y in zip(traces[a], traces[b])])
                result['pair_disagreement'][label] = dict(
                    dreamsim_absolute_difference=abs(group[a]['dreamsim']-group[b]['dreamsim']),
                    rms_loss_2001_5000=float(np.sqrt(np.mean(loss_difference[1000:4000]**2))),
                    rms_loss_15001_29999=float(np.sqrt(np.mean(loss_difference[14000:]**2))),
                    interpretation='Posthoc descriptive diagnostic; not a replacement success endpoint')
            for label in ['native', 'gate', 'unbounded']:
                for ours, old in [('tail_dreamsim','tail'), ('dreamsim','mean'), ('seconds','seconds'), ('final_gaussians','count')]:
                    frozen = next(c for c in original['cases'] if c['capture'] == capture and c['seed'] == seed)
                    close(result[label][ours], frozen[label][old])
            cases.append(result)
            plots_data[capture,seed] = {a:np.array([(r['step'],r['count']) for r in t])[::100] for a,t in traces.items()}
    assert len(rows) == 30 and counts['PNG_hash_checks'] == 600 and len(per_view) == 300
    avg = lambda label, measure, subset=cases: statistics.mean(c[label][measure] for c in subset)
    capture_cases = {c:[x for x in cases if x['capture']==c] for c in ['t02', 't04']}
    checks = dict(tail_five_percent=avg('gate','tail_dreamsim') <= .95*avg('native','tail_dreamsim'),
        both_capture_tails_improve=all(avg('gate','tail_dreamsim',v)<avg('native','tail_dreamsim',v) for v in capture_cases.values()),
        at_least_four_cases=sum(c['gate']['tail_dreamsim']<c['native']['tail_dreamsim'] for c in cases)>=4,
        mean_margin=avg('gate','dreamsim')-avg('native','dreamsim')<=.005,
        capture_mean_margins=all(avg('gate','dreamsim',v)-avg('native','dreamsim',v)<=.01 for v in capture_cases.values()),
        runtime=avg('gate','seconds')<=1.10*avg('native','seconds'),
        population=avg('gate','final_gaussians')<=1.10*avg('native','final_gaussians'),
        removing_gate_weakens_benefit=avg('gate','tail_dreamsim')<avg('unbounded','tail_dreamsim'))
    assert checks == original['checks']
    assert original['decision'] == ('PASS_TO_R4_DESIGN' if all(checks.values()) else 'NO_GO')
    summary = {cap:{label:{m:avg(label,m,subset) for m in ['tail_dreamsim','dreamsim','psnr','ssim','lpips','seconds','final_gaussians','peak_memory_bytes']}
               for label in ['native','gate','unbounded']} for cap,subset in dict(all=cases, **capture_cases).items()}
    scheduler = subprocess.run(['sacct','-X','-j','22527167,22527168,22527416,22527417', '-n','-P',
        '--format=JobID%30,Account,State,ExitCode,ElapsedRaw,Start,End,AllocTRES%100'],
        text=True,capture_output=True,check=True).stdout
    (output/'SACCT_GPU.tsv').write_text(scheduler)
    tasks = [line.split('|') for line in scheduler.splitlines() if line]
    assert len(tasks) == 36 and all(t[1:4] == ['ml_at_uva','COMPLETED','0:0'] for t in tasks)
    assert all('gres/gpu=1' in t[7] for t in tasks)
    gpu_seconds = sum(int(t[4]) for t in tasks)
    assert gpu_seconds <= 36*3600
    timeline = [(datetime.datetime.fromisoformat(t[i]),delta) for t in tasks for i,delta in [(5,1),(6,-1)]]
    concurrent = maximum = 0
    for _,delta in sorted(timeline):
        concurrent += delta; maximum=max(maximum,concurrent)
    assert concurrent == 0 and maximum <= 2
    resources = dict(GPU_seconds=gpu_seconds, GPU_hours=gpu_seconds/3600, declared_cap_hours=36,
                     scientific_fits=30, correctness_probes=6, failures=0, maximum_concurrency=maximum)
    package = dict(status='AUDIT_PASS', scientific_decision=original['decision'], counts=counts,
        checks=checks, summary=summary, cases=cases, rows=rows, event_summaries=event_summaries,
        resources=resources, source_inputs_outputs_sha256=evidence,
        interpretation='Independent recomputation by separate code, not an independent human reviewer. No new training/rendering/metric scoring.',
        reporting_test_scored=False, human_ratings_collected=False,
        root_outcome='NO_GO' if original['decision']=='NO_GO' else 'R4_DESIGN_ELIGIBLE')
    write(output/'AUDIT.json', package)
    for name, data in [('RUNS.csv',rows),('PER_VIEW.csv',per_view),('GATE_EVENTS.csv',event_summaries)]:
        keys=[k for k in data[0] if k != 'tail_views']
        with (output/name).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
            writer.writerows({k:r[k] for k in keys} for r in data)
    write(output/'VIEWER_DATA.json', dict(rows=per_view, images=[dict(capture=c,seed=s,arm=a,paths=p) for (c,s,a),p in paths.items()]))
    make_figures(output, cases, rows, plots_data, paths, per_view, active)
    print(json.dumps(dict(status=package['status'],decision=package['scientific_decision'],summary=summary,counts=counts,resources=resources),indent=2),flush=True)


def make_figures(output, cases, rows, plots_data, paths, per_view, active):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10})
    colors={'native':'#24549a','gate':'#c24931','unbounded':'#41896f'}
    labels={'native':'Native (2 repeats)','gate':'Joint gate (2 repeats)','unbounded':'Unbounded control'}
    def save(fig,name):
        fig.tight_layout();fig.savefig(output/f'{name}.png',dpi=160)
        fig.savefig(output/f'{name}.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    x=np.arange(6)
    for k,label in enumerate(['native','gate','unbounded']):
        axes[0].bar(x+(k-1)*.24,[c[label]['tail_dreamsim'] for c in cases],width=.24,label=labels[label],color=colors[label])
        axes[1].bar(x+(k-1)*.24,[c[label]['dreamsim'] for c in cases],width=.24,color=colors[label])
    for ax,title in zip(axes,['Worst-20%-view DreamSim','Whole-view mean DreamSim']):
        ax.set_xticks(x,[f"{c['capture']}\ns{c['seed']}" for c in cases]);ax.set_title(title+' (lower better)');ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8);save(fig,'quality_by_case')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for arm,style in [('native','o'),('native_repeat','o'),('gate','s'),('gate_repeat','s'),('unbounded','^')]:
        selected=[r for r in rows if r['arm']==arm];label='gate' if arm.startswith('gate') else 'native' if arm.startswith('native') else 'unbounded'
        axes[0].scatter([r['final_gaussians']/1e6 for r in selected],[r['dreamsim'] for r in selected],c=colors[label],marker=style,label=arm)
        axes[1].scatter([r['seconds']/60 for r in selected],[r['tail_dreamsim'] for r in selected],c=colors[label],marker=style)
    axes[0].set_xlabel('Final Gaussian count (millions)');axes[0].set_ylabel('Mean DreamSim (lower better)');axes[0].legend(fontsize=7)
    axes[1].set_xlabel('Startup + training + preview minutes');axes[1].set_ylabel('Tail DreamSim (lower better)')
    for ax in axes:ax.grid(alpha=.2)
    save(fig,'cost_quality')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,case in zip(axes.flat,cases):
        for arm in ARMS:
            p=plots_data[case['capture'],case['seed']][arm]
            color=colors['gate' if arm.startswith('gate') else 'native' if arm.startswith('native') else 'unbounded']
            ax.plot(p[:,0],p[:,1]/1e6,label=arm,color=color,ls='--' if arm.endswith('repeat') else '-',lw=.9)
        ax.set_title(f"{case['capture']} seed{case['seed']}");ax.set_xlabel('Training step');ax.set_ylabel('Millions of Gaussians');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=6);save(fig,'population_paths')
    r2=read(active/'r2/RESULTS.json')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].bar(np.arange(4),[100*(1-c['ratio']) for c in r2['cases']],color='#41896f')
    axes[0].axhline(50,color='black',ls='--',label='Frozen screen: 50%')
    axes[0].set_xticks(np.arange(4),[f"{c['capture']} s{c['seed']}" for c in r2['cases']]);axes[0].set_ylabel('RMS disagreement reduction (%)');axes[0].set_title('R2: joint-history intervention passed');axes[0].legend(fontsize=8)
    changes=[100*(c['gate']['tail_dreamsim']/c['native']['tail_dreamsim']-1) for c in cases]
    axes[1].bar(np.arange(6),changes,color=[('#41896f' if v<0 else '#c24931') for v in changes])
    axes[1].axhline(0,color='black',lw=.7);axes[1].axhline(-5,color='black',ls='--')
    axes[1].set_xticks(np.arange(6),[f"{c['capture']}\ns{c['seed']}" for c in cases]);axes[1].set_ylabel('Tail DreamSim change (%) — lower better');axes[1].set_title('R3: stability-motivated rule failed')
    save(fig,'mechanism_vs_quality')
    for case in cases:
        capture,seed=case['capture'],case['seed']
        relevant=[r for r in per_view if r['capture']==capture and r['seed']==seed]
        lookup={(r['arm'],r['image_stem']):r for r in relevant}
        stems=sorted(paths[capture,seed,'native'])
        worst=[]
        for arms in [['native','native_repeat'],['gate','gate_repeat']]:
            stem=max(stems,key=lambda s:statistics.mean(lookup[a,s]['dreamsim'] for a in arms))
            if stem not in worst:worst.append(stem)
        fig,axes=plt.subplots(len(worst),6,figsize=(16,3.4*len(worst)),squeeze=False)
        for j,stem in enumerate(worst):
            for k,arm in enumerate(['GT']+ARMS):
                relative=paths[capture,seed,'native'][stem]['gt'] if arm=='GT' else paths[capture,seed,arm][stem]['pred']
                axes[j,k].imshow(Image.open(output/relative));axes[j,k].axis('off')
                title='Ground truth' if arm=='GT' else f"{arm}\nDS {lookup[arm,stem]['dreamsim']:.4f}"
                axes[j,k].set_title(title,fontsize=9)
                if k==0:axes[j,k].text(0,-.05,stem,transform=axes[j,k].transAxes,fontsize=8)
        fig.suptitle(f'{capture} seed{seed} — union of native/gate worst-view choices; exploratory visual review',fontsize=12)
        save(fig,f'panel_{capture}_s{seed}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--active',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();main(args.active,args.output)
