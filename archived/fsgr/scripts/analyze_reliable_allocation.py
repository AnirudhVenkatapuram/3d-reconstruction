"""R1: read-only trajectory/allocation audit of the completed AUTH-94 campaign."""
from pathlib import Path
import argparse,collections,hashlib,json,math,statistics
import numpy as np

ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research')
REFERENCES=['native','native_repeat','disabled','disabled_repeat','quota_uniform']

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def tail(metrics):
    values=sorted((x['dreamsim'] for x in metrics['per_image']),reverse=True)
    return statistics.mean(values[:max(1,math.ceil(.2*len(values)))])

def load_trace(path):
    values=[json.loads(x) for x in Path(path).read_text().splitlines() if x]
    steps=np.array([x['step'] for x in values],dtype=np.int64)
    assert np.array_equal(steps,np.arange(1001,30000)),str(path)
    return dict(step=steps,loss=np.array([x['loss'] for x in values]),
                count=np.array([x['count'] for x in values]),camera=[x['stem'] for x in values])

def compare_trace(a,b):
    assert np.array_equal(a['step'],b['step'])
    cameras=[int(a['step'][i]) for i,(x,y) in enumerate(zip(a['camera'],b['camera'])) if x!=y]
    def first(mask):
        ids=np.flatnonzero(mask)
        return int(a['step'][ids[0]]) if len(ids) else None
    delta=b['loss']-a['loss']
    windows={}
    for lo,hi in [(1001,1100),(1101,2000),(2001,5000),(5001,15000),(15001,29999)]:
        m=(a['step']>=lo)&(a['step']<=hi)
        windows[f'{lo}_{hi}']=dict(rms_loss=float(np.sqrt(np.mean(delta[m]**2))),
            mean_absolute_loss=float(np.mean(np.abs(delta[m]))),
            max_population_difference=int(np.max(np.abs(b['count'][m]-a['count'][m]))))
    return dict(first_loss_difference=first(delta!=0),first_population_difference=first(a['count']!=b['count']),
        first_camera_difference=cameras[0] if cameras else None,camera_mismatches=len(cameras),
        final_population_difference=int(b['count'][-1]-a['count'][-1]),windows=windows,
        count_timing='Trace written inside train_iteration; density callbacks run afterwards. A step1100 event appears in trace count1101.')

def lineage(path,n):
    with np.load(path) as z:ids=z['prefix_ancestor']
    assert ids.ndim==1 and len(ids)==n and ids.min()>=0
    counts=np.bincount(ids);positive=counts[counts>0];p=positive/positive.sum();k=max(1,math.ceil(.01*len(positive)))
    return dict(population=n,surviving_ancestors=len(positive),max_descendants=int(positive.max()),
        effective_ancestors=float(np.exp(-np.sum(p*np.log(p)))),
        top1percent_surviving_ancestor_share=float(np.sort(positive)[-k:].sum()/n)),counts

def total_variation(a,b):
    n=max(len(a),len(b));x=np.pad(a,(0,n-len(a)))/a.sum();y=np.pad(b,(0,n-len(b)))/b.sum()
    return float(np.abs(x-y).sum()/2)

def main(out):
    out.mkdir(exist_ok=True)
    if (out/'RESULTS.json').exists():raise RuntimeError('Preserve completed R1 outputs')
    path=ROOT/'20261101_component_attribution_v1/NEW_ATTRIBUTION_RESULTS.json';final=read(path)
    assert final['completed']==final['expected']==94
    inputs={str(path):sha(path)};runs=[];traces={};lineages={};camera_ok=True
    for row in final['rows']:
        directory=Path(row['directory']);m=read(directory/'validation/metrics_dreamsim.json')
        assert row['status']=='complete' and row['metrics']==m and m['step']==29999 and m['reporting_test_scored'] is False
        r=dict(study=row['study'],capture=row['capture'],protocol=row['protocol'],seed=row['seed'],arm=row['arm'],
            directory=str(directory),metrics=m['aggregate'],discovery_worst20_dreamsim=tail(m),
            tail_endpoint_status='Retrospective discovery diagnostic; prospective confirmation endpoint is frozen separately in PLAN.')
        audit=row['audit'];r['final_gaussians']=audit.get('final_gaussians');r['seconds']=audit.get('seconds')
        if row['study'].startswith('growth'):
            key=(row['study'],row['seed'],row['arm']);trace_path=directory/'training_trace.jsonl';traces[key]=load_trace(trace_path)
            inputs[str(trace_path)]=sha(trace_path)
            anc=directory/'final_prefix_ancestry.npz';ls,counts=lineage(anc,audit['final_gaussians']);r['lineage']=ls;lineages[key]=counts;inputs[str(anc)]=sha(anc)
            events=audit['growth'];r['growth_operations']=dict(events=len(events),
                duplicate=sum(e['selected'] for e in events if e['operation']=='duplicate'),
                split=sum(e['selected'] for e in events if e['operation']=='split'),
                remove=sum(e['selected'] for e in events if e['operation']=='remove'))
            qs=audit['quota_events'];r['quota']=None
            if qs:
                assert all(e['native_duplicate']==e['selected_duplicate'] and e['native_split']==e['selected_split'] for e in qs)
                assert all(e['changed_duplicate']%2==0 and e['changed_split']%2==0 for e in qs)
                for e in qs:
                    if row['arm']=='quota_uniform':assert e['changed_duplicate']==e['changed_split']==0
                selected=sum(e['native_duplicate']+e['native_split'] for e in qs)
                split=sum(e['native_split'] for e in qs);forced=sum(e['forced_split'] for e in qs)
                r['quota']=dict(events=len(qs),selected_total=selected,
                    reassigned_total=sum((e['changed_duplicate']+e['changed_split'])//2 for e in qs),
                    reassigned_fraction=sum((e['changed_duplicate']+e['changed_split'])/2 for e in qs)/max(1,selected),
                    forced_split_fraction=forced/max(1,split),
                    periods=[dict(period=label,events=sum(predicate(e) for e in qs),
                        split_total=sum(e['native_split'] for e in qs if predicate(e)),
                        forced_total=sum(e['forced_split'] for e in qs if predicate(e)),
                        reassigned=sum((e['changed_duplicate']+e['changed_split'])//2 for e in qs if predicate(e)))
                        for label,predicate in [('before4000',lambda e:e['step']<4000),('from4000',lambda e:e['step']>=4000)]],
                    matches_current_state_native_counts=True,matches_other_runs_final_counts=False)
            selected_summaries=[]
            for step in [2000,4000,14000]:
                for operation in ['duplicate','split','remove']:
                    p=directory/f'growth_{step:05d}_{operation}.npz'
                    if not p.exists():continue
                    with np.load(p) as z:
                        means=z['means'];scales=z['scales'];ids=z['prefix_ancestor'];assert len(means)==len(scales)==len(ids)
                        selected_summaries.append(dict(step=step,operation=operation,count=len(ids),
                            center_median=np.median(means,axis=0).tolist(),center_iqr=(np.quantile(means,.75,axis=0)-np.quantile(means,.25,axis=0)).tolist(),
                            maximum_axis_scale_quantiles=np.quantile(scales.max(axis=1),[.5,.9,.99]).tolist()))
                    inputs[str(p)]=sha(p)
            r['sampled_parent_geometry']=selected_summaries
            r['geometry_limitation']='Parent positions/scales sampled at2000/4000/14000 in model coordinates; not metric geometry accuracy or camera-distance evidence.'
        else:
            stats=audit.get('statistics',{});r['feature_audits']={k:v for k,v in stats.items() if k in
                ['feature_active_steps','teacher_rng_unchanged','teacher_frozen','rgb_path_audit','feature_gradient_audit','matched_gt_audit',
                 'zero_feature_gradient_steps','actual_feature_rgb_gradient_norm_after_zero']}
        runs.append(r)
    comparisons=[]
    for study in ['growth_t02','growth_t04']:
        for seed in [42,43,44]:
            for candidate,reference in [('native_repeat','native'),('disabled','native'),('disabled_repeat','disabled'),
                ('quota_uniform','native'),('quota_error','quota_uniform'),('quota_attention','quota_uniform'),('quota_shifted','quota_uniform'),
                ('quota_shifted','quota_attention'),('threshold_aligned','disabled'),('threshold_shifted','threshold_aligned')]:
                a=(study,seed,reference);b=(study,seed,candidate);c=compare_trace(traces[a],traces[b]);camera_ok &= c['camera_mismatches']==0
                c.update(study=study,seed=seed,candidate=candidate,reference=reference,
                         final_ancestor_total_variation=total_variation(lineages[a],lineages[b]))
                comparisons.append(c)
    native=[c for c in comparisons if c['candidate']=='native_repeat']
    assert len(runs)==94 and len(traces)==60 and len(lineages)==60 and len(native)==6
    gate=bool(camera_ok and all(c['first_loss_difference'] is not None and c['first_population_difference'] is not None for c in native))
    result=dict(runs=runs,trace_comparisons=comparisons,native_repeat_comparisons=native,
        coverage=dict(endpoints=94,growth_traces=60,lineages=60,full_trace_camera_checks=len(comparisons)),
        source_inputs_sha256=inputs,
        decision=dict(R1='PASS_TO_R2' if gate else 'STOP_REVIEW_COMPARABILITY',
            reason='Matched camera sequences; repeated actual-native branches show loss and population divergence. Missing full decision masks means observation alone cannot isolate topology mediation.' if gate else 'Camera parity or repeat divergence gate did not pass.',
            causal_topology_mechanism_established=False,novel_method_established=False,new_training_submitted=False),
        missing_evidence=['AUTH94 stores growth counts and sampled parent geometry/ancestry, not every exact operation mask/RNG tape.',
            'H1 still needs an intervention prescribing topology history while leaving continuous optimization active.',
            'Source routing supports feature-to-growth coupling as a possibility; it does not show that coupling caused any specific quality failure.',
            'No generalization claim beyond this harness/random-initialized campus cohort.'])
    write(out/'RESULTS.json',result)
    lines=['# R1: existing-evidence diagnosis','',f'Decision: **{result["decision"]["R1"]}**.','',result['decision']['reason'],'',
        'All94 endpoints,60 full trajectories and60 final ancestry vectors accounted for. Full-trace camera parity was checked, including steps after the first population difference. No new training, rendering or scoring.','',
        '## Actual-native repeat sensitivity','','| Capture | Seed | First loss difference | First population difference | RMS loss difference2001–5000 | Ancestor distribution TV |',
        '|---|---:|---:|---:|---:|---:|']
    for c in native:lines.append(f'| {c["study"]} | {c["seed"]} | {c["first_loss_difference"]} | {c["first_population_difference"]} | {c["windows"]["2001_5000"]["rms_loss"]:.8f} | {c["final_ancestor_total_variation"]:.6f} |')
    lines+=['','## Interpretation','','Repeated native branches diverge despite verified matching start states. Uniform quota changes zero current-state masks but also develops different final trajectories. This weakens causal interpretations of old versus fresh quality gaps; it does not prove all gains are noise.','',
        'Aligned attention is not supported as the source of useful information in these settings. Shifted quota is capture-dependent. Feature gradients enter the shared image-to-Gaussian optimization graph, so their effect on density statistics needs a separate intervention from feature-value or map-alignment controls.','',
        'Current-state quota equality is verified within each run; different final counts are expected after fields evolve independently. Forced screen splits and sampled parent statistics are in RESULTS.json; ancestry concentration is a distributional diagnostic, not proof of better geometry.','',
        'Counts in training_trace are logged before the AFTER_TRAIN_ITERATION density callback. A growth event recorded at step1100 is reflected in count1101; this is callback order, not a missing optimizer update.','',
        '## Missing evidence before a method claim','',*['- '+x for x in result['missing_evidence']],'',
        'Next: bounded R2 topology-replay pilot in PLAN.md. A fixed recorded history is a diagnostic oracle, not the proposed deployable remedy.']
    (out/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    # Scientific plots remain standalone artifacts, without browser dependencies.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True)
    for i,study in enumerate(['growth_t02','growth_t04']):
        for j,seed in enumerate([42,43,44]):
            ax=axes[i,j]
            for arm in ['native','native_repeat','quota_uniform','quota_shifted']:
                t=traces[study,seed,arm];ax.plot(t['step'][::50],t['count'][::50]/1e6,label=arm,lw=1)
            ax.set_title(f'{study} seed{seed}');ax.set_ylabel('Gaussians (millions)');ax.set_xlabel('Training step');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'population_paths.png',dpi=160);fig.savefig(out/'population_paths.pdf');plt.close(fig)
    print(json.dumps(dict(coverage=result['coverage'],decision=result['decision'],native_repeat=native),indent=2)[:6000])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output)
