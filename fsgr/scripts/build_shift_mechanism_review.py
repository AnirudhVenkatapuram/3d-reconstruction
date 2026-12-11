"""Summarize frozen shift diagnostics without modifying models or scored images."""
import argparse, hashlib, json, shutil, statistics
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return json.loads(Path(path).read_text())


def build(stage):
    stage = Path(stage)
    out = stage / 'review'
    if out.exists():
        raise RuntimeError('Preserve existing review')
    out.mkdir()
    (out / 'images').mkdir()
    maps = read(stage / 'map_audit/RESULTS.json')
    pixels = read(stage / 'pixel_counterfactuals/RESULTS.json')
    regions = {r['stem']: r['box_xyxy_pixels'] for r in read(stage / 'REGIONS.json')['regions']}
    replay = []
    font = ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf', 16)
    for path in sorted((stage / 'replay').glob('*/RESULTS.json')):
        data = read(path)
        assert data['gaussian_parameters_unchanged'] and data['training_cameras'] == 85
        assert data['original_validation_render_max_abs_difference'] <= 1 / 255 + 1e-5
        scope_rows = []
        for scope in ['all', 'near055']:
            prefix = path.parent / 'projection'
            a = np.load(prefix / f'image_000055_aligned_{scope}.npz')
            s = np.load(prefix / f'image_000055_shifted_{scope}.npz')
            aa, ss = a['mean_priority'], s['mean_priority']
            delta = ss - aa
            valid = a['accumulation'][..., 0] > .1
            roi = np.zeros_like(valid)
            roi[265:400, 365:660] = True
            scope_rows.append(dict(scope=scope, roi_mean_delta=float(delta[roi & valid].mean()),
                                   outside_roi_mean_delta=float(delta[~roi & valid].mean())))
            values = [aa, ss, (delta + 1) / 2]
            panel = Image.new('RGB', (1500, 430), 'white')
            for i, (v, label) in enumerate(zip(values, ['aligned placement', 'shifted placement', 'shifted minus aligned'])):
                cm = colormaps['coolwarm' if i == 2 else 'inferno']
                im = Image.fromarray(np.uint8(cm(np.clip(v, 0, 1))[..., :3] * 255))
                draw = ImageDraw.Draw(im)
                draw.rectangle(regions['image_000055'], outline='lime', width=3)
                im.thumbnail((490, 370))
                panel.paste(im, (i * 500 + 5, 50))
                ImageDraw.Draw(panel).text((i * 500 + 5, 10), label, fill='black', font=font)
            panel.save(out / 'images' / f'{path.parent.name}_{scope}_projection.png')
        near_rows = [r for r in data['rows'] if r['near055']]
        replay.append(dict(model=path.parent.name, gaussians=data['gaussians'],
            original_render_max_abs_difference=data['original_validation_render_max_abs_difference'],
            gaussian_parameters_unchanged=True, projection_stats=scope_rows,
            mean_near_sampled_priority={k: statistics.mean(r['replay'][k]['mean_sampled_priority'] for r in near_rows)
                                        for k in ['aligned', 'shifted']}))
        for stem in [r['stem'] for r in near_rows]:
            z = np.load(path.parent / 'training' / (stem + '_priority_replay.npz'))
            a, s = z['priority_aligned'][0].astype(float), z['priority_shifted'][0].astype(float)
            panel = Image.new('RGB', (1500, 330), 'white')
            for i, (v, label, cm) in enumerate([(z['masked_rgb'].transpose(1, 2, 0), 'final-field dropout RGB', None),
                    (a, 'aligned priority, same error', 'inferno'), (s, 'shifted priority, same error', 'inferno'),
                    ((s-a+1)/2, 'shifted minus aligned', 'coolwarm')]):
                arr = v if cm is None else colormaps[cm](np.clip(v, 0, 1))[..., :3]
                im = Image.fromarray(np.uint8(np.clip(arr, 0, 1)*255)).resize((365, 274))
                panel.paste(im, (i*375, 45))
                ImageDraw.Draw(panel).text((i*375+3, 8), label, fill='black', font=font)
            panel.save(out / 'images' / f'{path.parent.name}_{stem}_replay.png')

    pairs = []
    for row in pixels['rows']:
        seed, stem = row['seed'], row['stem']
        scores = {v['name']: v['dreamsim'] for v in row['variants']}
        sources = {}
        for key in ['gt', 'aligned', 'shifted']:
            name = f's{seed}_{stem}_{key}.png'
            shutil.copyfile(row['source'][key], out / 'images' / name)
            sources[key] = 'images/' + name
        crop = Image.new('RGB', (1200, 240), 'white')
        for i, key in enumerate(['gt', 'aligned', 'shifted']):
            im = Image.open(out / sources[key]).crop(regions[stem])
            im.thumbnail((390, 185))
            crop.paste(im, (i*400+5, 45))
            label = key if key == 'gt' else f'{key} whole-image DS {scores[key]:.5f}'
            ImageDraw.Draw(crop).text((i*400+5, 10), label, font=font, fill='black')
        crop.save(out / 'images' / f's{seed}_{stem}_crops.png')
        pairs.append(dict(seed=seed, stem=stem, scores=scores, sources=sources))
    names = [v['name'] for v in pixels['rows'][0]['variants'] if 'tile_' not in v['name']]
    means = {scope: {name: statistics.mean(p['scores'][name] for p in pairs
                        if scope == 'all15' or p['stem'] == 'image_000055') for name in names}
             for scope in ['all15', 'view055']}
    per_view = {stem: dict(aligned=statistics.mean(p['scores']['aligned'] for p in pairs if p['stem']==stem),
                           shifted=statistics.mean(p['scores']['shifted'] for p in pairs if p['stem']==stem))
                for stem in sorted({p['stem'] for p in pairs})}
    clipping = {name: dict(mean=statistics.mean(v['clipped_fraction'] for r in pixels['rows'] for v in r['variants'] if v['name']==name),
                          maximum=max(v['clipped_fraction'] for r in pixels['rows'] for v in r['variants'] if v['name']==name))
                for name in names if 'sigma' in name}
    summary = dict(pairs=pairs, means=means, per_view=per_view, clipping=clipping, replay=replay,
                   map_summary=maps['summary'], neighbors=maps['neighbors'],
                   evidence_type='Posthoc validation diagnostics, not a new confirmatory experiment',
                   historical_training_priorities_recovered=False, reporting_test_scored=False,
                   teacher_maps_on_heldout_images=False, models_modified=False,
                   completed_jobs=['22167488','22167494','22167495','22167512_0','22167512_1','22167512_2','22167512_3','22167512_4','22167512_5'],
                   plan_sha256=hashlib.sha256((stage/'PLAN.json').read_bytes()).hexdigest())
    (out / 'RESULTS.json').write_text(json.dumps(summary, indent=2)+'\n')
    plt.rcParams.update({'font.size': 11})
    fig, ax = plt.subplots(figsize=(8, 4))
    stems = list(per_view)
    ax.bar(np.arange(5)-.18, [per_view[s]['aligned'] for s in stems], .36, label='Aligned')
    ax.bar(np.arange(5)+.18, [per_view[s]['shifted'] for s in stems], .36, label='Shifted')
    ax.set_xticks(range(5), [s[-3:] for s in stems]);ax.set_ylabel('DreamSim, lower is better')
    ax.set_xlabel('Validation view (mean over three training seeds)');ax.legend();fig.tight_layout()
    fig.savefig(out/'images/per_view.png',dpi=170);plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    a = [r['detail_stats']['aligned']['edge_strength_ratio_to_uniform'] for r in maps['rows']]
    s = [r['detail_stats']['shifted']['edge_strength_ratio_to_uniform'] for r in maps['rows']]
    ax.scatter(a,s,alpha=.65);bounds=[min(a+s)-.04,max(a+s)+.04];ax.plot(bounds,bounds,'k--',lw=1)
    ax.set(xlabel='Aligned edge overlap / uniform',ylabel='Shifted edge overlap / uniform',title='No systematic move toward more image edges (85 views)')
    fig.tight_layout();fig.savefig(out/'images/edge_overlap.png',dpi=170);plt.close(fig)
    table = ''.join(f'<tr><td>{label}</td><td>{means["all15"][key]:.6f}</td><td>{means["view055"][key]:.6f}</td></tr>' for key,label in [
        ('aligned','Original aligned run'),('shifted','Original shifted run'),
        ('shifted_low_aligned_high_sigma4.0','Shifted broad appearance + aligned fine detail (sigma 4)'),
        ('aligned_low_shifted_high_sigma4.0','Aligned broad appearance + shifted fine detail (sigma 4)'),
        ('shifted_low_aligned_high_sigma12.0','Shifted broad appearance + aligned fine detail (sigma 12)'),
        ('aligned_low_shifted_high_sigma12.0','Aligned broad appearance + shifted fine detail (sigma 12)'),
        ('aligned_to_shifted_inside_roi','Aligned image with only structural ROI replaced'),
        ('aligned_to_shifted_outside_roi','Aligned image with only outside ROI replaced')])
    data = dict(pairs=pairs, map_stems=[r['stem'] for r in maps['rows']], neighbors=maps['neighbors'], replay=replay)
    page = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Why did shifted attention score better?</title>
<style>body{font:17px/1.5 system-ui;color:#153049;background:#f4f6fa;max-width:1500px;margin:auto;padding:24px}h1,h2{line-height:1.2}h2{margin-top:48px}p{max-width:1050px}.note{background:#e0edf9;border-left:5px solid #216099;padding:16px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:14px}figure{margin:0;background:white;padding:10px;border-radius:7px}img{max-width:100%;height:auto}figure img{width:100%}figcaption{font-size:15px}select{font:inherit;max-width:100%;padding:7px;margin:6px}table{border-collapse:collapse;background:white}th,td{padding:10px;border-bottom:1px solid #ccd6df;text-align:left}.scroll{overflow-x:auto}.wide{width:100%}a{color:#165c9b}.small{font-size:15px}</style>
<h1>Why did shifted attention score better?</h1><p class="note"><b>The best-supported explanation is less broad obstruction, rather than better fine-detail targeting.</b> The shift changes growth priorities on the same geometry. It does not systematically move the guide onto more edges. Most of the aggregate score gain comes from one validation camera, 055, where a large veil hides less of the scene in the shifted reconstruction. This is a mechanism diagnosis, not a reliable positive FSGR result.</p>
<p>85 training photographs, five validation cameras, three seeds. These were held-out validation views: their photographs were excluded from student fitting and teacher attention extraction. The ten reserved reporting views remain unscored. All diagnostic jobs completed successfully; no model was updated.</p>
<h2>1. Where did the guide move?</h2><p>The old and new maps contain exactly the same values. The new map cyclically moves those values by a deterministic, image-specific offset, wrapping at image borders. Bright means higher guide rank, not proven human importance. Red in the difference panel means the shifted map gives more weight; blue means less. Every training image is available below.</p>
<label>Training image <select id="map"></select></label><div class="grid" id="maps"></div>
<p>For 055, the six nearest training-camera centers are 081, 083, 094, 008, 027 and 087; orientation differences are approximately 6–15 degrees. The nearest, 081, includes a foreground person. In these images, the old map emphasizes a broad band around the building and cars. The shift usually reduces that band and increases sky/pavement weights. Camera proximity is not proof of surface correspondence.</p>
<div class="grid"><figure><img src="images/edge_overlap.png" alt="Edge-overlap scatter"><figcaption>The shift improves this edge proxy in only 43/85 images; median ratios to uniform are 0.994 aligned and 1.000 shifted. Edges include pavement texture, vegetation and people.</figcaption></figure><figure><img src="images/per_view.png" alt="Per-view mean DreamSim"><figcaption>View 055 improves strongly. Averaged over the other four cameras, shifted is worse by 0.01186. Three seeds on one scene are not independent-scene replication.</figcaption></figure></div>
<h2>2. What changed in the actual predictions?</h2><label>Seed <select id="seed"><option>42</option><option selected>43</option><option>44</option></select></label><label>Validation view <select id="view"></select></label><div class="grid" id="predictions"></div><img class="wide" id="crops" alt="Fixed structural ROI crops">
<p>AI visual review: seed43/055 has a large gray veil in the aligned output; the shifted output exposes much more facade and entrance, while retaining severe streaks. Seed44 also exposes more scene and produces fewer dominant white streaks. Seed42 has a smaller difference and mixed detail quality. The shifted output still has missing or distorted content. These are visible severity differences, not evidence of clean recovery of high-frequency structure.</p>
<h2>3. Separate broad appearance from fine detail</h2><p>For each of the 15 pairs, a Gaussian blur separates low spatial frequencies (broad colors/shapes) from a high-frequency residual (fine detail, but also sharp artifacts). We swap these components and re-score the resulting composite. Sigma is measured in native 1008 × 756 image pixels; both sigma 4 and 12 were declared before these diagnostic scores. Composite images are artificial and do not correspond to a rendered 3D model.</p>
<div class="scroll"><table><thead><tr><th>Image or diagnostic composite</th><th>All 15 pairs</th><th>View 055, three seeds</th></tr></thead><tbody>TABLE</tbody></table></div>
<p>Lower DreamSim is better. Importing only shifted high-frequency detail does not reproduce the gain; at sigma 4 it worsens the three-seed mean on 055 (two seeds worsen; seed43 is essentially unchanged). Broad appearance carries more of the advantage. At sigma 12, both hybrids are worse than the full shifted image, showing cross-scale interactions. This is not an additive attribution. Depending on the combination, roughly 0.8–1.2% of channel values clip on average (maximum about 4%); seams, clipping and nonlinear DreamSim affect the comparison.</p>
<label>055 composite seed <select id="hybridSeed"><option>42</option><option selected>43</option><option>44</option></select></label><img class="wide" id="hybrids" alt="Diagnostic composites for view055"><div class="grid" id="tiles"></div>
<p>Tile panels replace one 4 × 4 region at a time. Positive numbers mean lower DreamSim after replacement. On seed43 the largest benefit includes the facade at the left and entrance areas, where the gray veil is removed. Effects differ by seed and cannot be summed. The structural ROI is only 5.2% of image area, so replacing outside it covers far more pixels; that comparison alone does not measure semantic importance.</p>
<h2>4. Does placement change the growth signal on a fixed model?</h2><p>Yes. Each of six final checkpoints was replayed read-only on all 85 training cameras. For a given checkpoint and training camera, both maps see the <b>same rendered image, same reconstruction error and same Gaussian centers</b>. Only guide placement changes. The displayed RGB uses a reproducible 10% Gaussian dropout mask and gray background. These are final-checkpoint surrogate priorities, not the priority history used while fitting.</p>
<label>Fixed final model <select id="model"></select></label><label>Nearby training camera <select id="near"></select></label><img class="wide" id="replayImage" alt="Fixed-field priority replay"><p id="replayStats"></p>
<p>The original rule lowers a Gaussian's growth threshold as mean sampled priority increases: threshold = base / (1 + lambda × mean priority). Near 055, shifted placement reduces mean sampled priority from approximately 0.70–0.73 to 0.51–0.53 on every fixed final field. This supports altered spatial growth pressure. It does not imply fewer Gaussians overall: shifted fits actually have about 1.299 million versus 1.239 million on average.</p>
<img class="wide" id="projection" alt="Projected Gaussian priority footprint"><p class="small">Footprint above: priorities sampled from the six nearby training cameras, accumulated per Gaussian and projected into camera 055 with alpha normalization. Green box is the fixed structural ROI. Same final geometry in all three panels; inferno 0–1, signed difference −1 to +1. This is <b>not</b> a teacher attention map extracted from held-out RGB. A foreground veil can hide the facade footprint, as in seed43 aligned.</p>
<h2>What this establishes, and what it leaves open</h2><p>The output-score advantage is concentrated in reduced large artifacts on 055 and is not reproduced by transferring fine detail alone. The placement intervention demonstrably changes the growth signal even when current error and geometry are fixed. A plausible training mechanism is that the original broad image-position bias favors unstable foreground or occluding geometry, while the shift changes that feedback loop. We have not measured historical ancestry, depth or growth events of the occluding Gaussians, so their precise cause remains unresolved.</p>
<p>A decisive next training experiment would fork one complete training state into aligned, repeated-aligned, vertical-only shift, horizontal-only shift and the original two-axis shift. Keep camera queues, RNG, optimizer and density-control state identical at the fork, then log growth histories and occluder contributions. This tests whether moving the horizontal band explains the effect and separates it from run variability; it has not been launched as part of this diagnostic report.</p>
<p><a href="RESULTS.json">Summary and all composite scores</a> · <a href="../map_audit/index.html">All 85 map overlays</a> · <a href="../pixel_counterfactuals/RESULTS.json">Raw pixel diagnostics</a> · <a href="../PLAN.json">Frozen plan and source/input hashes</a> · <a href="FINDINGS.md">Research notes</a></p>
<script>const D=DATA;const el=id=>document.getElementById(id);function options(id,values,selected){el(id).replaceChildren(...values.map(v=>{let o=new Option(v,v);o.selected=v===selected;return o}))}function card(src,label){let f=document.createElement('figure'),a=document.createElement('a'),i=document.createElement('img'),c=document.createElement('figcaption');a.href=src;i.src=src;i.alt=label;c.textContent=label;a.append(i);f.append(c,a);return f}
options('map',D.map_stems,'image_000081');function showMap(){el('maps').replaceChildren(...['reference','aligned','shifted','delta','detail'].map(k=>card('../map_audit/images/'+el('map').value+'_'+k+'.png',k)))}el('map').onchange=showMap;showMap();
options('view',[...new Set(D.pairs.map(p=>p.stem))],'image_000055');function showPair(){let p=D.pairs.find(p=>p.seed===+el('seed').value&&p.stem===el('view').value);el('predictions').replaceChildren(...['gt','aligned','shifted'].map(k=>card(p.sources[k],k+(k==='gt'?'':' • DreamSim '+p.scores[k].toFixed(5)))));el('crops').src='images/s'+p.seed+'_'+p.stem+'_crops.png'}el('view').onchange=showPair;el('seed').onchange=showPair;showPair();
function showHybrids(){let s=el('hybridSeed').value;el('hybrids').src='../inspection/seed'+s+'_hybrids.png';el('tiles').replaceChildren(...['aligned_to_shifted','shifted_to_aligned'].map(k=>card('../pixel_counterfactuals/images/s'+s+'_image_000055_'+k+'_tile_gains.png',k.replaceAll('_',' '))))}el('hybridSeed').onchange=showHybrids;showHybrids();
options('model',D.replay.map(r=>r.model),'seed43_aligned');options('near',D.neighbors.image_000055.map(r=>r.stem),'image_000081');function showReplay(){let m=el('model').value,r=D.replay.find(r=>r.model===m);el('replayImage').src='images/'+m+'_'+el('near').value+'_replay.png';el('projection').src='images/'+m+'_near055_projection.png';el('replayStats').textContent='Across these six nearby training cameras, mean priority sampled at visible Gaussian centers: aligned '+r.mean_near_sampled_priority.aligned.toFixed(4)+', shifted '+r.mean_near_sampled_priority.shifted.toFixed(4)+'. Gaussian parameters remained unchanged.'}el('model').onchange=showReplay;el('near').onchange=showReplay;showReplay();</script></html>'''
    page = page.replace('TABLE', table).replace('DATA', json.dumps(data))
    (out / 'index.html').write_text(page)
    findings = '''# Shift mechanism diagnosis, 2026-10-29

Completed: exact overlays on all85 training images;15 validation image pairs ×42 scored diagnostic variants; read-only all85-camera replay of all6 final models. Jobs22167488/494/495 and22167512_0–5 succeeded. Parameters unchanged; saved055 outputs reproduce within0.001961. Reporting10 views unscored. No heldout teacher maps, SGD, or new full-fit study.

## Findings

- Guide values are identical before/after a deterministic per-image cyclic shift. Median edge-overlap ratios to uniform: aligned0.99382, shifted1.00021; shifted higher on43/85. No systematic new emphasis on fine detail.
- All15-pair mean DreamSim aligned0.296338, shifted0.276301. View055 aligned0.483722 ->shifted0.336112, while the other4 views average delta+0.011857 (worse). These are validation diagnostics on one capture, not an independent confirmation.
- Sigma4 shifted low frequencies+aligned high frequencies scores0.279089; aligned low+shifted high0.308074. On055:0.380887 vs0.525159. Fine-detail transfer alone does not reproduce the gain. Sigma12 versions0.290883/0.307415 across15, and0.445381/0.511826 on055. Interactions across scales matter.
- Swapping only the fixed structural055 ROI gives0.444517; swapping everything outside gives0.361516. ROI area5.226%, so this is not a semantic-importance or normalized-area attribution. These composites are diagnostic, not reconstructions; nonlinear score, seams and clipping prevent additive causal percentages.
- Visual review all3 seeds055: less dominant veil/streak obstruction, most dramatic43; mixed detail, remaining severe artifacts. Nearby training maps show a broad high-priority horizon/building/car band in the aligned guide that moves largely to sky/pavement when shifted.
- Fixed-field replay, same RGB/error/Gaussian centers: near055 mean sampled priority drops from0.699–0.730 to0.511–0.534 across all6 models. The priority placement changes growth pressure. Final checkpoints do not contain historical priority/gradient/ancestry traces; replay does not establish which growth event created a veil.
- Shifted has MORE total final Gaussians (mean1,298,503 vs1,239,172), so explanation cannot be global sparsification. A spatially altered growth feedback is plausible but unproven.

## Limits and next falsification

Single capture, three seeds, five correlated validation views, posthoc result diagnosis. Ground-truth luminance gradients measure edges/textures, not human importance. Raw camera-token attention is nearly uniform and ranked, so visible map contrast is not calibrated certainty. Pixel high-frequency residual includes sharp artifacts, not only useful details. Composites clip roughly0.8–1.2% of channel values on average, max~4%; no additive tile/frequency attribution. Replay uses final29999 state, fixed gray background and deterministic10% dropout; not exact historical training priorities.

A matched-state training fork with aligned/repeated-aligned/vertical-only/horizontal-only/full-shift arms and logged growth/occluder histories would distinguish horizontal-band movement from generic perturbation. It is a proposed follow-up, not submitted. No positive attention-specific or publication-ready generalization claim is established by these diagnostics.
'''
    (out / 'FINDINGS.md').write_text(findings)
    print(json.dumps(dict(review=str(out),pairs=len(pairs),replayed_models=len(replay),training_maps=len(maps['rows']))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path, required=True)
    build(parser.parse_args().stage)
