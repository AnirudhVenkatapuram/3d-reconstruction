"""Descriptive native comparisons, keeping each experiment's reference fixed."""
from pathlib import Path
import collections,csv,hashlib,json,statistics

BASE=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research')
OUT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build():
    if (OUT/'COMPARISONS.json').exists():raise RuntimeError('Preserve inventory')
    inputs={};rows=[];pending=[]
    def source(path):
        path=BASE/path;inputs[str(path)]=sha(path);return read(path)
    def normalize(r,capture,protocol,case=None):
        t=r['task'];case=Path(case or t['case']);out=case/t['arm'];metric=out/'validation/metrics_dreamsim.json'
        m=read(metric)
        if m['step']!=29999 or m.get('reporting_test_scored') is not False:raise RuntimeError('Not final validation')
        if r.get('validation_metric_sha256') and sha(metric)!=r['validation_metric_sha256']:raise RuntimeError('Source metric changed')
        if m['aggregate']['dreamsim']!=r.get('aggregate',m['aggregate'])['dreamsim']:raise RuntimeError('Stored mean mismatch')
        inputs[str(metric)]=sha(metric)
        return dict(capture=capture,protocol=protocol,seed=t.get('seed',42),arm=t['arm'],directory=str(out),aggregate=m['aggregate'],per_image=m['per_image'])
    def compare(cohort,candidate,native,kind,external=False):
        a,b=candidate['per_image'],native['per_image'];by={x['image_stem']:x for x in b}
        assert set(by)=={x['image_stem'] for x in a}
        for x in a:
            assert x['ground_truth_sha256']==by[x['image_stem']]['ground_truth_sha256']
            assert x['source_sha256']==by[x['image_stem']]['source_sha256']
        rows.append(dict(cohort=cohort,capture=candidate['capture'],protocol=candidate['protocol'],seed=candidate['seed'],arm=candidate['arm'],kind=kind,
            dreamsim=candidate['aggregate']['dreamsim'],native_dreamsim=native['aggregate']['dreamsim'],
            better=candidate['aggregate']['dreamsim']<native['aggregate']['dreamsim'],
            views_better=sum(x['dreamsim']<by[x['image_stem']]['dreamsim'] for x in a),views_total=len(a),
            per_view=[dict(stem=x['image_stem'],candidate=x['dreamsim'],native=by[x['image_stem']]['dreamsim'],delta=x['dreamsim']-by[x['image_stem']]['dreamsim']) for x in a],
            all_metrics=candidate['aggregate'],native_all_metrics=native['aggregate'],candidate=candidate['directory'],native=native['directory'],
            reused_native_reference=external,shared_complete_prefix=False))
    controls={'disabled','drop_zero','drop_zero_repeat','rdr_zero','rdr_zero_repeat','uniform_adc','template_adc','quota_uniform'}
    cheap=source('20261028_wriva_original_components_v2/CHEAP_FULL_RESULTS.json')['rows'];native={}
    for r in cheap:
        protocol=r['task']['protocol'];r=normalize(r,'t02',protocol,BASE/'20261028_wriva_original_components_v2/cases'/protocol)
        if r['arm']=='native':native[protocol]=r
    for r in cheap:
        protocol=r['task']['protocol']
        if r['task']['arm']!='native':compare('original_components',normalize(r,'t02',protocol,BASE/'20261028_wriva_original_components_v2/cases'/protocol),native[protocol],'disabled_control' if r['task']['arm']=='disabled' else 'original_component')
    dense=source('20261028_t02_global_attention_ablation_v1/ATTENTION_ABLATION_RESULTS.json')['rows'];refs={r['task']['seed']:normalize(r,'t02','reconstruction') for r in dense if r['task']['arm']=='native'}
    for r in dense:
        if r['task']['arm']!='native':compare('dense_genuine_attention',normalize(r,'t02','reconstruction'),refs[r['task']['seed']],'control' if r['task']['arm'] in controls else 'variant')
    attention=source('20261029_attention_complete_review_v1/RESULTS.json')['rows'];refs={(r['capture'],r['task']['seed']):normalize(r,r['capture'],'heldout') for r in attention if r['task']['arm']=='native'}
    for r in attention:
        if r['task']['arm']=='native':continue
        compare('heldout_attention_and_quota',normalize(r,r['capture'],'heldout'),refs[(r['capture'],r['task']['seed'])],
            'disabled_control' if r['task']['arm']=='disabled' else 'allocation_control' if r['task']['arm']=='quota_uniform' else 'control' if r['task']['arm'] in controls else 'variant',
            external=r['task']['arm'].startswith('quota_') or 'followup' in r['task']['case'])
    for name,filename,capture in [('dropout_consistency','20261029_dropout_completed_review_v1/RESULTS.json','t02'),('t04_new_dropout','20261029_t04_dropout_diagnostic_replication_v1/FOLLOWUP_RESULTS.json','t04')]:
        for r in source(filename)['rows']:
            compare(name,normalize(r,capture,'heldout'),refs[(capture,r['task']['seed'])],
                'disabled_control' if r['task']['arm'] in controls else 'variant',external=True)
    stage=BASE/'20261029_t02_feature_budget_completion_v1';plan=source('20261029_t02_feature_budget_completion_v1/PLAN.json');new_refs={}
    for t in plan['tasks']:
        if t['arm']!='native':continue
        case=Path(plan['cases'][t['case']]);m=case/'native/validation/metrics_dreamsim.json'
        if m.exists():new_refs[t['case']]=normalize(dict(task=dict(arm='native',seed=42)), 't02',t['protocol'],case)
    for stage_name in ['20261029_t02_feature_budget_completion_v1','20261029_t02_feature_budget_zero_control_v1']:
        plan=source(stage_name+'/PLAN.json')
        for t in plan['tasks']:
            if t['arm']=='native':continue
            case=Path(plan['cases'][t['case']]);m=case/t['arm']/'validation/metrics_dreamsim.json'
            if not m.exists() or t['case'] not in new_refs:
                pending.append(dict(case=t['case'],arm=t['arm'],reason='candidate or corresponding native endpoint incomplete'));continue
            compare('feature_budget_'+t['case'],normalize(dict(task=dict(arm=t['arm'],seed=42)),'t02',t['protocol'],case),new_refs[t['case']],
                'disabled_control' if t['arm']=='disabled' else 'zero_feature_combination_control' if t['arm']=='full_b0' else 'feature_variant',external=t['arm']=='full_b0')
    grouped=collections.defaultdict(list)
    for r in rows:grouped[(r['cohort'],r['capture'],r['protocol'],r['arm'],r['kind'])].append(r)
    summary=[]
    for key,rs in grouped.items():
        mean=statistics.mean(r['dreamsim'] for r in rs);native=statistics.mean(r['native_dreamsim'] for r in rs)
        summary.append(dict(cohort=key[0],capture=key[1],protocol=key[2],arm=key[3],kind=key[4],mean=mean,native_mean=native,
            mean_better=mean<native,absolute_reduction=native-mean,relative_reduction_percent=100*(native-mean)/native,
            seeds_better=sum(r['better'] for r in rs),seeds=len(rs),view_pairs_better=sum(r['views_better'] for r in rs),view_pairs=sum(r['views_total'] for r in rs),
            reused_native_reference=any(r['reused_native_reference'] for r in rs)))
    result=dict(scope='Completed canonical WRIVA image-feature/attention/densification/regularization studies28–30October. Earlier geometric-prior revisions and legacy export protocols are outside this inventory.',
        definition='Better means lower final whole-image validation DreamSim than the declared native reference for the same capture,protocol,seed and exact reference pixels. Not an all-metric,causal,significance or visual-superiority claim.',
        rows=rows,summary=summary,pending=pending,input_sha256=inputs,reporting_test_scored=False,
        paired_study_exclusion='The newer paired-state study has no separately named plain-native fork. Its disabled controls are used for mechanism attribution, not counted here as native Splatfacto.',
        full_architecture_status='Default beta0.1 Full runs failed resource guards; completed small-beta Full dense runs remain worse than their native control. No positive completed Full-original-architecture claim.',
        warning='Native references for followup/quota/dropout are reused by fixed identity; they are not contemporaneous shared-state forks. Seeds and views within one site are not independent-site replication.')
    (OUT/'COMPARISONS.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=['cohort','capture','protocol','arm','kind','mean','native_mean','mean_better','absolute_reduction','relative_reduction_percent','seeds_better','seeds','view_pairs_better','view_pairs','reused_native_reference']
    with (OUT/'all_comparisons.csv').open('w',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(summary)
    wins=[s for s in summary if s['mean_better']]
    lines=['# Where did an FSGR variant beat native?','','Lower final whole-image validation DreamSim, matched capture/protocol/seed/reference pixels. All comparisons and negative means remain in the CSV/JSON. This is descriptive, not component attribution.','','| Cohort | Capture/protocol | Variant | Native | Variant | Seeds better | View pairs better | Type |','|---|---|---|---:|---:|---:|---:|---|']
    for s in wins:lines.append(f'| {s["cohort"]} | {s["capture"]}/{s["protocol"]} | {s["arm"]} | {s["native_mean"]:.6f} | {s["mean"]:.6f} | {s["seeds_better"]}/{s["seeds"]} | {s["view_pairs_better"]}/{s["view_pairs"]} | {s["kind"]} |')
    lines += ['',result['warning'],'',result['full_architecture_status'],'',result['paired_study_exclusion'],
        '', 'Notable tradeoffs: shifted quota beats native in all3 t02 seed means but only5/15 view pairs. Uniform quota improves10/15 pairs and error quota11/15. Dense feature1e-5 wins only1/5 views (061), regressing the other4. Treat all of these as cases to isolate, not mechanisms already proven.']
    (OUT/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    (OUT/'AUDIT.json').write_text(json.dumps(dict(canonical_comparisons=len(summary),positive_mean_comparisons=len(wins),per_seed_comparisons=len(rows),source_metrics_checked=True,exact_ground_truth_hash_match=True,inputs=inputs,reporting_test_scored=False,source_sha256=sha(__file__)),indent=2)+'\n')
    print(json.dumps(dict(comparisons=len(summary),positive_means=len(wins),pending=len(pending),path=str(OUT/'FINDINGS.md'))))


if __name__=='__main__':build()
