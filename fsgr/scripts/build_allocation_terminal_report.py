"""Build the R5 no-go report from independently verified R3 artifacts."""
from pathlib import Path
import argparse
import html
import json
import statistics


def build(folder):
    audit=json.loads((folder/'AUDIT.json').read_text())
    assert audit['status']=='AUDIT_PASS' and audit['scientific_decision']=='NO_GO'
    if (folder/'FINDINGS.md').exists():raise RuntimeError('Preserve existing terminal report')
    total=audit['summary']['all'];native,gate,unbounded=(total[k] for k in ['native','gate','unbounded'])
    tail_pct=100*(gate['tail_dreamsim']/native['tail_dreamsim']-1)
    mean_pct=100*(gate['dreamsim']/native['dreamsim']-1)
    time_pct=100*(1-gate['seconds']/native['seconds'])
    count_pct=100*(1-gate['final_gaussians']/native['final_gaussians'])
    wins=sum(c['gate']['tail_dreamsim']<c['native']['tail_dreamsim'] for c in audit['cases'])
    lines=['# Reliable Gaussian allocation: terminal NO_GO', '',
        '6 November 2026. The bounded cycle is complete. The publication objective is unmet.', '',
        'The replay mechanism pilot passed; the single deployable remedy failed its frozen quality and ablation gates. '
        'All30 final fits and six correctness probes completed with no resource/infrastructure failure. '
        'No setting was changed after outcomes, and independent-scene confirmation was not launched.', '',
        '| Equal-weight six-case mean | Native (repeat-averaged) | Joint gate (repeat-averaged) | Unbounded ablation |',
        '|---|---:|---:|---:|']
    for key,label in [('tail_dreamsim','Worst20%-view DreamSim ↓'),('dreamsim','Whole-view mean DreamSim ↓'),
                      ('psnr','PSNR ↑'),('ssim','SSIM ↑'),('lpips','LPIPS ↓'),
                      ('final_gaussians','Final Gaussians'),('seconds','New fitting span + startup/preview seconds')]:
        fmt='.0f' if key=='final_gaussians' else '.2f' if key=='seconds' else '.6f'
        lines.append('| '+label+' | '+' | '.join(format(total[k][key],fmt) for k in ['native','gate','unbounded'])+' |')
    lines += ['',f'Tail DreamSim worsens by{tail_pct:.2f}%; whole mean worsens by{mean_pct:.2f}% '
              f'({gate["dreamsim"]-native["dreamsim"]:+.6f} absolute). Only{wins}/6 case tails improve; four were required. '
              'Both capture-level tail means worsen. Removing the gate gives a lower overall tail score than using it.', '',
              f'The gate uses{count_pct:.1f}% fewer final Gaussians and{time_pct:.1f}% less measured startup/training time. '
              'These savings accompany worse perceptual quality. The measured time excludes the shared historical native0–1000 prelude; '
              'allocated GPU/evaluation time is reported separately. They are not quality-neutral efficiency gains.', '',
              '## Frozen gate decision', '', '| Check | Result |','|---|---|']
    lines += [f'| {name} | {"PASS" if value else "FAIL"} |' for name,value in audit['checks'].items()]
    lines += ['', '## Every capture and seed', '',
              '| Capture | Seed | Native tail | Gate tail | Unbounded tail | Gate change |',
              '|---|---:|---:|---:|---:|---:|']
    for c in audit['cases']:
        n,g,u=(c[k]['tail_dreamsim'] for k in ['native','gate','unbounded'])
        lines.append(f'| {c["capture"]} | {c["seed"]} | {n:.6f} | {g:.6f} | {u:.6f} | {100*(g/n-1):+.2f}% |')
    lines += ['', '## What happened', '',
        'All six t02 gate/repeat fits rejected131/131 proposed batches. Their final populations remain equal to their '
        'step1000 populations (about80–81k), while native final populations average about1.30M. '
        'At t02, every logged proposal ratio exceeds the fixed0.25 threshold; the smallest is about0.435. '
        'This is the specified all-or-none rule blocking refinement, not an unrecorded point cap.', '',
        'The six t04 gate runs accepted92,2,1,2,1,0 out of123 batches. The two seed42 repeats end with304,391 and150,289 '
        'Gaussians. The local bound did not guarantee stable acceptance histories across independent repeats.', '',
        'PSNR and SSIM improve in both captures while DreamSim and LPIPS worsen. The metrics therefore expose a tradeoff '
        'rather than unanimous degradation. Visual observations are separately labeled as AI observations in VISUAL_REVIEW.md; '
        'they are not human ratings or geometry measurements.', '',
        'The whole-batch gate vetoes pruning together with cloning/splitting, and opacity resets remain outside the gate. '
        'This study cannot attribute the failure to one operation, prove that all trust-region allocation rules fail, or '
        'predict that a different threshold would succeed. No threshold sweep or second remedy is permitted in this cycle.', '',
        '## What remains supported', '',
        'R2 prescribed the joint allocation history, including parent identities/counts/order and split RNG, and reduced '
        'repeated-run training-loss RMS by61–79% in all four capture/seed cases. This remains positive mechanism evidence '
        'within the tested native harness. It does not establish held-out quality improvement, variance explained, a '
        'deployable method, semantic attention utility or independent-site generalization.', '',
        '## Audit and cost', '',
        f'The separate audit checked{audit["counts"]["first_forward_checks"]} restored first-forward/state proofs, '
        f'{audit["counts"]["trace_rows"]:,} training trace rows, '
        f'{audit["counts"]["PNG_hash_checks"]} scored PNG hashes, '
        f'{audit["counts"]["canonical_GT_pixel_checks"]} decoded canonical GT images, all30 checkpoint hashes, '
        'source/input hashes, lineage lengths, camera sequences, and every logged gate decision. '
        'Its recomputed endpoint and gate results match the immutable collector exactly. This is independent '
        'recomputation by different code, not an independent investigator.', '',
        f'R3 consumed{audit["resources"]["GPU_hours"]:.3f} allocated GPU-hours including six probes,30 fits and evaluation, '
        'below the36-hour cap; maximum GPU concurrency was2 under ml_at_uva. '
        'The earlier R2 diagnostic used0.435 GPU-hours. No scientific runs remain active.', '',
        '## Stopping decision', '',
        'R3=FAIL; R4=NOT_RUN because its entry gate failed; R5=COMPLETE with terminal NO_GO. '
        'The specific frozen JRTG recipe is rejected. The broader allocation hypothesis is not disproved. '
        'Structural preservation and image efficiency remain parked. A new design decision is required before '
        'another method, sweep, larger budget or alternative direction. Authors remain pending; nothing is submitted.', '',
        'Open index.html for all300 actual predictions and20 ground truths, all30 rows and the six contact sheets. '
        'AUDIT.json preserves file identities and independent recomputation; RUNS.csv, PER_VIEW.csv and GATE_EVENTS.csv '
        'retain detailed numbers. No human ratings were collected for these outputs.']
    (folder/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    claims=[
        ('Matching starts can develop different native trajectories','SUPPORTED in this harness','R1; R2 state/camera proofs','Two related campus captures; CUDA/execution-path effects remain.'),
        ('Joint topology history mediates loss disagreement','SUPPORTED by short diagnostic','R2 PASS4/4;61–79% RMS reduction','Joint oracle intervention includes split RNG; not a deployable method.'),
        ('JRTG correctly implements the frozen local rule','SUPPORTED within audited checks','8CPU checks,6GPU probes,30fits;2286 decisions','Local RGB displacement only; not a general quality guarantee.'),
        ('JRTG improves perceptual held-out reconstruction','REJECTED for this frozen recipe','R3 tail+4.43%; mean+33.12%; LPIPS worsens','Discovery validation only; small target sets.'),
        ('JRTG has a useful efficiency gain at preserved quality','NOT SUPPORTED','Faster/fewer Gaussians, worse perceptual metrics','The quality/resource joint gate fails.'),
        ('All metrics and every individual image worsen','FALSE','PSNR/SSIM improve; some images/case tails improve','Keep local wins without redefining the global gate.'),
        ('The attention mechanism caused improvement','NOT TESTED by this cycle','No teacher or attention in R2/R3','Historical FSGR negatives/mixed results are unchanged.'),
        ('True geometry or important-region preservation improves','NOT ESTABLISHED','No new geometric ground truth/human ratings','Attractive renderings and AI impressions are insufficient.'),
        ('A main-conference method is ready','NOT ESTABLISHED','R3 failed; R4 not run','Evidence package and outline are not a submission-ready positive paper.'),
    ]
    matrix=['# Claim/evidence matrix','','| Claim | Decision | Evidence | Limit |','|---|---|---|---|']
    matrix += ['| '+' | '.join(row)+' |' for row in claims]
    (folder/'CLAIM_EVIDENCE.md').write_text('\n'.join(matrix)+'\n')
    protocol='''# Protocol and reproduction references

This is the terminal package for the6November2026 closure of the bounded reliable
allocation cycle. No new fitting, rendering or learned-metric scoring was performed
for this report; original fitted fields and scored images are preserved.

Thirty final fits: two captures t02/t04, seeds42/43/44, five arms native,
native-repeat, gate, gate-repeat and unbounded. Actual SplatfactoModel in every arm;
guidance-disabled FSGR is not the native reference. Fixed WRIVA cameras and black
backgrounds; common verified native0–1000 prelude, then newly fit1001–29999.
Fitting images:85(t02)/255(t04). Discovery validation:5/15 images; reporting test:
10/30 images. Renderer-fitting and gate probes exclude both reserved target sets.
Teacher context is empty. No new camera calibration was fit; upstream WRIVA pose
provider RGB exposure was not independently re-audited. Two campus captures are
not independent sites. See code/EXPOSURE_LEDGER.json for explicit image stems.

The fixed gate accepts the native joint clone/split/prune batch iff its maximum
two-anchor rendered RGB-L1 displacement/current RGB-L1 residual ratio is<=.25,
with residual floor1e-6. Anchors are deterministic fitting cameras. Rejection
restores field parameters/optimizer/strategy/RNG; normal statistics and opacity
reset rules continue. The unbounded arm performs the same work but always commits
finite proposals. It is not a matched-smaller-population control. Proposals in
legacy growth journals may be rejected; use committed counts and gate events.

Primary endpoint: mean of the worst ceil(.2N) per-view validation DreamSim values
within each run (one t02 view, three t04 views). First average the two native and
gate repeats within each capture/seed, then give all six cases equal weight.
Do not pool all pixels/views across captures or treat them as independent runs.
Whole mean DreamSim, PSNR, SSIM, LPIPS, population, peak memory and timing remain.
All R3 DreamSim artifacts use open_clip_vitb32, version0.2.1; preserve this metric
flavor when reproducing. LPIPS uses the frozen validator's AlexNet implementation.
PSNR/SSIM/LPIPS are recorded on unquantized native outputs; DreamSim uses the
saved PNG pipeline. Recomputing float-image metrics from PNGs need not be exact.

Quality, resource and ablation gates are retained verbatim in code/METHOD_SPEC_v1.md.
No threshold/seed/endpoint change, selective rerun or reporting-test optimization
is authorized after the failed gate. R3's startup/training time includes restoration,
previews and rollback, excludes the common historical prelude and downstream
evaluation, and is not a new-scene end-to-end time. GPU allocation/evaluation cost
is additionally reported from SACCT_GPU.tsv. Teacher-preparation cost is zero.

AUDIT.json records every verified source/input/output hash, including all30 final
checkpoints and scored images. The raw immutable campaign lives at
local_artifacts/fsgr_research/20261105_reliable_allocation_v1/r3/campaign_v1/.
Each t02/t04 PLAN.json pins the complete source snapshot, native library operators,
inputs and prefixes; execution.json records actual commands/job IDs. Installed
dependency and checkpoint files remain external to this lightweight image/report
package; data/checkpoint access is required for a training replication.

The packaged new method, orchestration, tests and audit source are under code/ and
source/. Recompute this read-only audit using the pinned ns2 Python environment,
the archived source/audit_joint_refinement_results.py, --active pointing to the
original active stage, and --output pointing to a NEW empty directory. Never
overwrite originals. Training entrypoints are retained for inspection; this
cycle's scientific cap and stopping rule do not authorize re-launching them.

index.html embeds its data and uses only local images. Its all-view browser opens
the original byte-identical scored PNGs. Contact sheets use the union of native
and gate worst-view selections by per-view repeat mean; that display selection
is descriptive and does not alter the frozen tail computation. Visual review is
AI observation, not independent human annotation or geometric measurement.
'''
    (folder/'PROTOCOL.md').write_text(protocol)
    outline='''# Main-conference manuscript outline and readiness decision

Status: evidence outline only,6November2026. The tested method is NO_GO; this is
not a submission-ready main-conference paper. Authors/affiliations remain pending.
No external publication/submission is authorized.

Possible research question: how do discrete Gaussian allocation histories amplify
small repeated-run differences, and why does limiting immediate rendering change
fail to preserve perceptual novel-view quality?

1. Motivation: distinguish optimization repeatability, local rendering continuity,
   representation capacity and held-out reconstruction quality. Do not claim all
   randomness is harmful or label the work as successful feature/attention steering.
2. Context: original3DGS; adaptive allocation/variance/consistency work; SAD-GS;
   Unified Loss-Aware Density Control;3DGS²-TR. The frozen method spec records the
   checked distinctions and abstract-only overlaps. Novelty is not established by
   finding no exact keyword match.
3. Controlled protocol: actual native versus disabled controls; complete-state
   restoration; matched first forward and camera queues; disjoint fitting/
   validation/reporting targets; renderer/teacher/calibration RGB exposure.
4. Mechanism experiment: explain A/B adaptive versus C/D replay, exact masks/order/
   count/RNG and what the joint intervention does and does not identify. Report
   all four cases, residual divergence and computation-path limitations.
5. Candidate and falsification: state the0.25 joint gate and local two-view bound,
   fixed six-case30-fit design, unbounded ablation and predeclared quality/cost gates.
6. Results: retain R2's positive diagnostic and R3's negative perceptual outcome.
   Show blocked t02 refinement, t04 repeat sensitivity, PSNR/SSIM versus LPIPS/
   DreamSim disagreement, costs, all seeds and occasional image-level wins.
7. Limits: two related random-initialized campus captures, small validation target
   sets, no fresh independent-scene confirmation, no new human/true-geometry data,
   joint rather than operation-specific attribution, no population-matched ablation.
8. Conclusion: a replay intervention supports topology-history mediation; the
   frozen local-continuity remedy does not deliver useful held-out perceptual gains.

Why the main-conference goal remains unmet: a general deployable gain is missing,
independent-site/strong-initialization confirmation was gated off, and novelty and
mechanism specificity need further evidence. Completing this outline does not
meet those scientific requirements. The prescribed cycle is complete; another
formulation or alternative needs a new design decision, not a rewritten success
criterion or a posthoc threshold sweep. No further study is activated here.
'''
    (folder/'MANUSCRIPT_OUTLINE.md').write_text(outline)
    viewer=json.loads((folder/'VIEWER_DATA.json').read_text())
    pathlookup={(r['capture'],r['seed'],r['arm']):r['paths'] for r in viewer['images']}
    case_data=[]
    for case in audit['cases']:
        capture,seed=case['capture'],case['seed']
        frames=[]
        for stem,paths in sorted(pathlookup[capture,seed,'native'].items()):
            item=dict(stem=stem,gt=paths['gt'],methods={})
            for arm in ['native','native_repeat','gate','gate_repeat','unbounded']:
                metric=next(r for r in viewer['rows'] if (r['capture'],r['seed'],r['arm'],r['image_stem'])==(capture,seed,arm,stem))
                item['methods'][arm]=dict(image=pathlookup[capture,seed,arm][stem]['pred'],**{k:metric[k] for k in ['dreamsim','psnr','ssim','lpips']})
            frames.append(item)
        case_data.append(dict(capture=capture,seed=seed,frames=frames))
    table=''.join('<tr><td>'+r['capture']+'</td><td>'+str(r['seed'])+'</td><td>'+html.escape(r['arm'])+'</td>'+''.join(f'<td>{r[m]:.5f}</td>' for m in ['tail_dreamsim','dreamsim','psnr','ssim','lpips'])+f'<td>{r["final_gaussians"]:,}</td><td>{r["seconds"]/60:.2f}</td><td>{r["accepted"]}/{r["accepted"]+r["rejected"]}</td></tr>' for r in audit['rows'])
    summary_table=''.join('<tr><td>'+label+'</td>'+''.join(f'<td>{total[k][m]:.6f}</td>' for k in ['native','gate','unbounded'])+'</tr>' for m,label in [('tail_dreamsim','Worst20%-view DreamSim ↓'),('dreamsim','Mean DreamSim ↓'),('psnr','PSNR ↑'),('ssim','SSIM ↑'),('lpips','LPIPS ↓')])
    document=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reliable allocation — final results, 6 November 2026</title><style>
body{font:16px/1.6 system-ui,sans-serif;background:#f3f5f7;color:#172434;margin:0}main{max-width:1380px;margin:auto;padding:28px}section{background:white;border:1px solid #dce1e6;border-radius:10px;padding:22px;margin:20px 0}h1,h2,h3{line-height:1.25}h1{font-size:2.1rem}.flag{color:#a02b20;font-weight:bold}.muted{color:#516273}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.card{background:#f3f5f7;padding:15px;border-radius:8px}.number{font-size:1.8rem;font-weight:700}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #dde2e7;text-align:right}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}img{max-width:100%;height:auto}select,button{font:inherit;padding:7px;margin:5px}.gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.tile{min-width:0}.tile h3{margin-bottom:4px}.tile p{font-size:13px}.tile img{width:100%;display:block;border:1px solid #ddd}a{color:#225da5}details{margin:12px 0}footer{font-size:14px;padding:16px;color:#516273}@media(max-width:750px){main{padding:12px}.cards,.gallery{grid-template-columns:1fr}section{padding:14px}}
</style><main><h1>Does controlling Gaussian refinement improve the reconstruction?</h1>
<p class="flag">Final decision: NO_GO for this frozen candidate. R2 passed; R3 failed. This cycle is complete.</p>
<p>We tested a rule that could veto an entire batch of Gaussian additions and removals when it changed two training images too much. All 30 final runs completed and passed the result audit. The rule was cheaper, but its average perceptual quality was worse. It does not advance to independent-scene confirmation.</p>
<section><h2>The main results</h2><div class="cards"><div class="card"><div class="number">+__TAIL__%</div>Worse worst20%-view DreamSim<br><span class="muted">Required: at least5% better</span></div><div class="card"><div class="number">+__MEAN__%</div>Worse whole-view DreamSim<br><span class="muted">Lower scores are better</span></div><div class="card"><div class="number">30/30</div>Completed fits, no infrastructure failures<br><span class="muted">All six correctness probes also passed</span></div></div>
<p>Results average repeats within each capture/seed, then give the six cases equal weight. The two captures are of one campus, not independent sites. These are held-out discovery-validation views, not reporting-test results.</p>
<div class="scroll"><table><tr><th>Metric</th><th>Native Splatfacto</th><th>Joint gate</th><th>Unbounded control</th></tr>__SUMMARY__</table></div>
<p>The unbounded control does the same previews and transaction work but accepts every finite proposal. Its lower perceptual error means removing the gate did not weaken a demonstrated quality benefit.</p><img src="quality_by_case.png" alt="All six capture-seed quality results"></section>
<section><h2>Why stability was worth testing—and why this rule failed</h2><p>The earlier replay experiment held the whole Gaussian growth history fixed. It reduced repeated-run training-loss disagreement by61–79% in all four cases. That supports a role for allocation history, but it does not say which history gives better images.</p>
<p>The new rule tried to bound immediate rendered change. In every t02 gate run it rejected all131 batches, leaving the model at its step1000 population of about80k Gaussians. In t04, acceptance was also sensitive: one seed42 run accepted92 batches while its repeat accepted only2. A local bound did not ensure a useful allocation history.</p><img src="mechanism_vs_quality.png" alt="Positive replay diagnostic alongside failed quality comparison"><p>R2 controls parent identities, counts, event order and split RNG together. It is an oracle diagnostic, not a deployable method. R3 is one failed formulation, not proof that reliable Gaussian allocation is impossible.</p><img src="population_paths.png" alt="All repeated population trajectories"></section>
<section><h2>Look at every actual image</h2><p>Choose any capture, seed and validation view. Images link to the original scored PNGs. The worst-view buttons are exploratory aids; they do not change the frozen endpoint. No current human ratings are present.</p><label>Capture / seed <select id="case"></select></label><label>View <select id="view"></select></label><button id="nativeWorst">Native worst-view mean</button><button id="gateWorst">Gate worst-view mean</button><div id="gallery" class="gallery"></div></section>
<section><h2>How can PSNR and SSIM improve while perceptual scores worsen?</h2><p>The metrics emphasize different errors. A smoother image can match broad colors and edges while losing detail. Here PSNR and SSIM improve in both captures, while LPIPS and DreamSim worsen. The contact sheets also show occasional local wins, not an improvement on every view or a blanket failure on every view.</p><p>In t02 seed44 view055, the gate retains more recognizable foreground content than the distorted native images. On view076 it loses facade and vegetation detail. Several difficult t04 outputs remain severely distorted across all methods. These are AI observations, not human preference ratings or measurements of true geometry.</p>__PANELS__</section>
<section><h2>Cost savings came with worse perceptual quality</h2><p>The gate used__COUNT__% fewer final Gaussians and__TIME__% less measured startup/training time. That time excludes the common historical native prelude. R3 used__GPU__ allocated GPU-hours including correctness probes and evaluation, below the36-hour cap. At most two A6000 jobs ran concurrently under ml_at_uva.</p><img src="cost_quality.png" alt="Cost and quality for every run"></section>
<section><h2>All 30 runs</h2><p>Tail and whole-image DreamSim and LPIPS are lower-better; PSNR and SSIM are higher-better. Native full runs do not use the gate, so their gate-event count is0/0.</p><div class="scroll"><table><tr><th>Capture</th><th>Seed</th><th>Arm</th><th>Tail DS</th><th>Mean DS</th><th>PSNR</th><th>SSIM</th><th>LPIPS</th><th>Gaussians</th><th>New fitting minutes</th><th>Accepted/events</th></tr>__TABLE__</table></div></section>
<section><h2>Evidence and stopping point</h2><p>All600 scored PNG hashes,300 canonical ground-truth pixel comparisons,30 checkpoint hashes and869,970 training trace rows passed the independent recomputation. No fitting, re-rendering, new learned-metric scoring or threshold search was performed for this report.</p><p>R4 confirmation was not launched because R3 failed. Structural preservation and image efficiency remain parked. A new design decision is needed before another research cycle. This evidence package is not a submission-ready main-conference method paper.</p><p><a href="FINDINGS.md">Full findings</a> · <a href="CLAIM_EVIDENCE.md">Claim/evidence matrix</a> · <a href="PROTOCOL.md">Protocol and reproduction</a> · <a href="VISUAL_REVIEW.md">AI visual observations</a> · <a href="MANUSCRIPT_OUTLINE.md">Manuscript outline/readiness</a> · <a href="AUDIT.json">Audit and hashes</a> · <a href="RUNS.csv">Run CSV</a> · <a href="PER_VIEW.csv">Per-view CSV</a> · <a href="GATE_EVENTS.csv">Gate diagnostics</a> · <a href="SACCT_GPU.tsv">GPU accounting</a></p></section><footer>6November2026. Actual saved outputs only. Author identities pending. No external submission or publication.</footer>
<script type="application/json" id="data">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent),arms=['native','native_repeat','gate','gate_repeat','unbounded'];
const caseSelect=document.getElementById('case'),viewSelect=document.getElementById('view'),gallery=document.getElementById('gallery');
data.forEach((item,i)=>caseSelect.add(new Option(item.capture+' / seed '+item.seed,i)));
function render(){const c=data[Number(caseSelect.value)],f=c.frames[Number(viewSelect.value)];gallery.replaceChildren();[['Ground truth',f.gt,null],...arms.map(a=>[a,f.methods[a].image,f.methods[a]])].forEach(([name,path,m])=>{const tile=document.createElement('article');tile.className='tile';const title=document.createElement('h3');title.textContent=name;const link=document.createElement('a');link.href=path;link.target='_blank';const img=document.createElement('img');img.src=path;img.alt=name+' '+f.stem;link.append(img);const text=document.createElement('p');text.textContent=m?'DS '+m.dreamsim.toFixed(4)+' · PSNR '+m.psnr.toFixed(2)+' · SSIM '+m.ssim.toFixed(3)+' · LPIPS '+m.lpips.toFixed(3):f.stem;tile.append(title,link,text);gallery.append(tile);});}
function reset(){viewSelect.replaceChildren();data[Number(caseSelect.value)].frames.forEach((f,i)=>viewSelect.add(new Option(f.stem,i)));render();}
function worst(prefix){const c=data[Number(caseSelect.value)];let max=-Infinity,best=0;c.frames.forEach((f,i)=>{const score=(f.methods[prefix].dreamsim+f.methods[prefix+'_repeat'].dreamsim)/2;if(score>max){max=score;best=i;}});viewSelect.value=best;render();}
caseSelect.onchange=reset;viewSelect.onchange=render;document.getElementById('nativeWorst').onclick=()=>worst('native');document.getElementById('gateWorst').onclick=()=>worst('gate');reset();
</script></main></html>'''
    panels=''.join(f'<details><summary>{c["capture"]} seed{c["seed"]} contact sheet</summary><a href="panel_{c["capture"]}_s{c["seed"]}.png"><img src="panel_{c["capture"]}_s{c["seed"]}.png" alt="{c["capture"]} seed{c["seed"]} worst-view contact sheet"></a></details>' for c in audit['cases'])
    replacements={'__TAIL__':f'{tail_pct:.1f}','__MEAN__':f'{mean_pct:.1f}','__COUNT__':f'{count_pct:.1f}',
        '__TIME__':f'{time_pct:.1f}','__GPU__':f'{audit["resources"]["GPU_hours"]:.3f}',
        '__SUMMARY__':summary_table,'__TABLE__':table,'__PANELS__':panels,
        '__DATA__':json.dumps(case_data).replace('<','\\u003c')}
    for key,value in replacements.items():document=document.replace(key,value)
    (folder/'index.html').write_text(document)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    build(parser.parse_args().folder)
