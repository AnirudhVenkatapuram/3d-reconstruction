#!/usr/bin/env python3
"""Independent, read-only audit of frozen all-100 t02 attention guide caches."""
from pathlib import Path
import csv
import hashlib
import html
import importlib.util
import json
import math
import shutil
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
CACHE = Path('/scratch/qzf7nj/wriva/fsgr_research/20261028_t02_global_attention_cache_v1')
PREVIEWS = ['image_000001', 'image_000020', 'image_000050', 'image_000055', 'image_000061', 'image_000076']
torch.set_num_threads(1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def midrank(values):
    _, inverse, counts = np.unique(values.ravel(), return_inverse=True, return_counts=True)
    ranks = (counts.cumsum().astype(np.float32) - .5 * counts.astype(np.float32)) / values.size
    return ranks[inverse].reshape(values.shape)


def spearman(a, b):
    aa, bb = midrank(a).ravel(), midrank(b).ravel()
    if aa.std() == 0 or bb.std() == 0:
        return None
    return float(np.corrcoef(aa, bb)[0, 1])


def heatmap(values, path, vmax=1):
    # Scientific false color only; no reference photograph is edited.
    rgba = plt.get_cmap('viridis')(np.clip(values / vmax, 0, 1))
    Image.fromarray(np.round(rgba[...,:3] * 255).astype('uint8')).save(path)


def summary(values):
    x = np.asarray(values, dtype=float)
    return dict(min=float(x.min()), median=float(np.median(x)), mean=float(x.mean()), max=float(x.max()))


def fmt(x, digits=4):
    return 'unknown' if x is None else f'{x:.{digits}f}'


def main():
    (ROOT/'assets').mkdir(exist_ok=True)
    plan = read(CACHE/'PLAN.json')
    manifest = read(CACHE/'cache_manifest.json')
    diag = read(CACHE/'DIAGNOSTICS.json')
    parity = read(CACHE/'GPU_PARITY.json')
    assert len(plan['training_stems']) == len(set(plan['training_stems'])) == 100
    stems = plan['training_stems']
    assert set(stems) == {f'image_{i:06d}' for i in range(1, 101)}
    assert parity['passed'] and parity['rng_unchanged'] and parity['teacher_frozen']
    assert all(v == 0 for v in parity['output_max_abs_difference'].values())
    assert sha(CACHE/'GPU_PARITY.json') == manifest['gpu_parity_sha256']
    assert sha(CACHE/'DIAGNOSTICS.json') == manifest['diagnostics_sha256']
    provenance = {name:read(CACHE/name/'provenance.json') for name in manifest['maps']}
    for name, p in provenance.items():
        assert sha(CACHE/name/'provenance.json') == manifest['maps'][name]['provenance_sha256']
        for filename, expected in p['cache_sha256'].items():
            assert sha(CACHE/name/filename) == expected
        assert {x['stem'] for x in read(CACHE/name/'index.json')['entries']} == set(stems)
    assert len(manifest['raw_sha256']) == 100
    for filename, expected in manifest['raw_sha256'].items():
        assert sha(CACHE/'raw'/filename) == expected
    pack = Path(plan['pack'])
    assert sha(pack/'transforms.json') == plan['transforms_sha256']
    transforms = read(pack/'transforms.json')
    paths = {Path(x['file_path']).stem:pack/x['file_path'] for x in transforms['frames']}
    assert set(paths) == set(stems)
    for relative, expected in plan['input_sha256'].items():
        assert sha(pack/relative) == expected
    recorded = {x['stem']:x for x in diag['rows']}
    rows, visual_values, attention_maps = [], {}, []
    magnitude_sum = np.zeros((518,518),dtype='float64')
    for stem in stems:
        context = plan['context_membership'][stem]
        assert len(context) == len(set(context)) == 4 and context[0] == stem
        assert set(context).issubset(stems)
        with np.load(CACHE/'raw'/f'{stem}.npz') as data:
            a, m = data['attention'].copy(), data['magnitude'].copy()
            mass, patch_mass = data['source_destination_mass'][0].copy(), data['source_destination_patch_mass'][0].copy()
        assert a.shape == m.shape == (37, 37) and np.isfinite(a).all() and np.isfinite(m).all()
        assert (a >= 0).all() and (mass >= patch_mass).all()
        assert np.max(np.abs(mass.sum(-1)-1)) < 1e-6
        with np.load(CACHE/'attention'/f'{stem}.npz') as d: attn = d['saliency'].copy()
        with np.load(CACHE/'magnitude'/f'{stem}.npz') as d: mag = d['saliency'].copy()
        with np.load(CACHE/'shuffled_attention'/f'{stem}.npz') as d: shifted = d['saliency'].copy()
        for values in [attn, mag, shifted]:
            assert values.shape == (518, 518) and np.isfinite(values).all()
            assert values.min() >= 0 and values.max() <= 1
        shift = provenance['shuffled_attention']['cyclic_shifts'][stem]
        assert np.array_equal(shifted, np.roll(attn, shift, axis=(0, 1)))
        assert np.array_equal(np.sort(attn.ravel()), np.sort(shifted.ravel()))
        iw, ih = Image.open(paths[stem]).size
        if iw >= ih: nw, nh = 518, round(ih*(518/iw)/14)*14
        else: nw, nh = round(iw*(518/ih)/14)*14, 518
        left, top = (518-nw)//2, (518-nh)//2
        mapping = provenance['attention']['map_coordinate_transforms'][stem]
        assert mapping == dict(original_wh=[iw,ih],resized_wh=[nw,nh],pad_left_top=[left,top],valid_wh=[nw,nh],cache_wh=[518,518])

        def align(raw):
            full = F.interpolate(torch.from_numpy(raw)[None,None], (518,518), mode='bilinear', align_corners=False)[0,0]
            valid = full[top:top+nh,left:left+nw]
            image_coords = F.interpolate(valid[None,None], (518,518), mode='bilinear', align_corners=False)[0,0].numpy()
            return full.numpy(), valid.numpy(), image_coords, midrank(image_coords).astype('float16')

        full, valid, aligned_raw, rebuilt_a = align(a)
        _, _, _, rebuilt_m = align(m)
        normalized = a.astype('float64') / a.sum(dtype='float64')
        entropy = float(-(normalized * np.log(normalized)).sum() / np.log(normalized.size))
        valid_probability = valid.astype('float64') / valid.sum(dtype='float64')
        valid_entropy_nats = -(valid_probability * np.log(valid_probability)).sum()
        sorted_mass = np.sort(normalized.ravel())[::-1]
        valid_sorted = np.sort(valid_probability.ravel())[::-1]
        rho_raw, rho_aligned = spearman(a,m), spearman(attn,mag)
        error_a = np.abs(attn.astype('float32')-rebuilt_a.astype('float32'))
        error_m = np.abs(mag.astype('float32')-rebuilt_m.astype('float32'))
        r = dict(stem=stem, context=context, original_wh=[iw,ih], resized_wh=[nw,nh], pad_left_top=[left,top],
            raw_attention_min=float(a.min()),raw_attention_max=float(a.max()), raw_mean=float(a.mean()),
            raw_std=float(a.std()),raw_coefficient_variation=float(a.std()/a.mean()),
            raw_max_over_mean=float(a.max()/a.mean()),raw_unique=int(np.unique(a).size),
            raw_normalized_entropy=entropy,raw_top10_percent_mass=float(sorted_mass[:math.ceil(a.size*.1)].sum()),
            valid_density_effective_fraction=float(np.exp(valid_entropy_nats)/valid_probability.size),
            valid_density_top10_percent_mass=float(valid_sorted[:math.ceil(valid_probability.size*.1)].sum()),
            valid_density_fraction_of_interpolated_target=float(valid.sum()/full.sum()),
            attention_rank_unique=int(np.unique(attn).size),magnitude_rank_unique=int(np.unique(mag).size),
            attention_rank_mean=float(attn.astype('float32').mean()),magnitude_rank_mean=float(mag.astype('float32').mean()),
            spearman_raw_attention_magnitude=rho_raw,spearman_aligned_rank_maps=rho_aligned,
            cross_view_key_mass=float((mass.sum()-np.trace(mass))/4),
            cross_view_patch_mass=float((patch_mass.sum()-np.trace(patch_mass))/4),
            all_patch_mass=float(patch_mass.sum()/4),special_key_mass=float(1-patch_mass.sum()/4),
            query_destination_mean_abs_deviation=float(np.abs(mass-mass.mean(axis=0)).mean()),
            attention_cpu_rebuild_mae=float(error_a.mean()),attention_cpu_rebuild_max_error=float(error_a.max()),
            magnitude_cpu_rebuild_mae=float(error_m.mean()),magnitude_cpu_rebuild_max_error=float(error_m.max()),
            row_probability_sum_error=float(np.max(np.abs(mass.sum(-1)-1))),
            cyclic_shift_exact=True,shift=shift)
        assert abs(entropy-recorded[stem]['within_target_patch_entropy']) < 1e-6
        rows.append(r)
        attention_maps.append(attn.astype('float32'))
        magnitude_sum += mag.astype('float64')
        if stem in PREVIEWS:
            # Read the frozen previews, preserving the original reference bytes.
            for label in ['reference','attention','magnitude','shifted_attention']:
                preview = CACHE/'previews'/f'{stem}_{label}.png'
                target = ROOT/'assets'/preview.name
                shutil.copyfile(preview,target)
                if label == 'reference':assert sha(preview)==sha(paths[stem])
                else:
                    arr={'attention':attn,'magnitude':mag,'shifted_attention':shifted}[label]
                    assert np.array_equal(np.asarray(Image.open(preview)),np.round(arr.astype('float32')*255).clip(0,255).astype('uint8'))
            raw_relative = aligned_raw/aligned_raw.mean()
            heatmap(raw_relative, ROOT/'assets'/f'{stem}_raw_relative.png',vmax=3)
            for label,values in [('attention_rank',attn),('magnitude_rank',mag),('shifted_rank',shifted)]:
                heatmap(values.astype('float32'),ROOT/'assets'/f'{stem}_{label}.png')
            visual_values[stem]=[np.array(Image.open(paths[stem])),raw_relative,attn,mag,shifted]
    assert {tuple(r['original_wh']) for r in rows} == {(1008,756)}
    attention_maps = np.stack(attention_maps)
    attention_sum = attention_maps.sum(axis=0,dtype='float64')
    attention_mean = attention_sum/len(stems)
    magnitude_mean = magnitude_sum/len(stems)
    for i,r in enumerate(rows):
        values = attention_maps[i].astype('float64')
        leave_one_out = (attention_sum-values)/(len(stems)-1)
        r['attention_to_leave_one_out_template_pearson'] = float(np.corrcoef(values.ravel(),leave_one_out.ravel())[0,1])
        r['attention_row_profile_variance_fraction'] = float(values.mean(axis=1).var()/values.var())
        r['attention_column_profile_variance_fraction'] = float(values.mean(axis=0).var()/values.var())
    # Independently execute the official frozen loader for the six fixed images.
    loader_path=CACHE/'source/python/vggt/utils/load_fn.py'
    spec=importlib.util.spec_from_file_location('_audit_official_vggt_loader',loader_path)
    loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
    official_checks=[]
    for stem in PREVIEWS:
        r=next(x for x in rows if x['stem']==stem);nw,nh=r['resized_wh'];left,top=r['pad_left_top']
        image=Image.open(paths[stem]).convert('RGB').resize((nw,nh),Image.Resampling.BICUBIC)
        expected=torch.ones(3,518,518)
        expected[:,top:top+nh,left:left+nw]=torch.from_numpy(np.array(image).transpose(2,0,1)).float()/255
        actual=loader.load_and_preprocess_images([str(paths[stem])],mode='pad')[0]
        assert torch.equal(actual,expected)
        official_checks.append(dict(stem=stem,exact_loader_pixels=True,original_wh=r['original_wh'],resized_wh=[nw,nh],pad_left_top=[left,top]))
    keys=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and not isinstance(v,bool)]
    aggregate={key:summary([r[key] for r in rows]) for key in keys}
    payload=dict(generated_utc=datetime.now(timezone.utc).isoformat(),cache=str(CACHE),count=100,
        source_sha256={n:sha(CACHE/n) for n in ['PLAN.json','cache_manifest.json','DIAGNOSTICS.json','GPU_PARITY.json']},
        source_helper_sha256=sha(Path(__file__)),
        checks=dict(raw_sha256_100=True,all_cache_provenance_and_npz_hashes=True,all_100_input_reference_hashes=True,
                    all_contexts_unique_four_training_views=True,all_cache_shapes_ranges_finite=True,
                    all_cyclic_shifts_exact_histogram_preserving=True,six_preview_pixels_verified=True,
                    all_100_coordinate_metadata_matches_official_formula=True,six_official_loader_pixel_parity=True),
        gpu_parity=parity,official_loader_checks=official_checks,aggregate=aggregate,rows=rows,
        scope='Guide-map audit only. No reconstruction quality, geometry accuracy or significance inference.')
    (ROOT/'AUDIT.json').write_text(json.dumps(payload,indent=2)+'\n')
    scalar_keys=[k for k,v in rows[0].items() if not isinstance(v,(list,dict))]
    with (ROOT/'per_image.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,scalar_keys);w.writeheader();w.writerows({k:r[k] for k in scalar_keys} for r in rows)

    fig,axes=plt.subplots(6,5,figsize=(18,17),layout='constrained')
    col_titles=['Reference photo (unaltered source)','Raw attention / valid-region mean','Attention percentile rank','Same-pass magnitude rank','Cyclic-shift placement control']
    for i,stem in enumerate(PREVIEWS):
        values=visual_values[stem]
        for j,val in enumerate(values):
            ax=axes[i,j]
            if j==0:ax.imshow(val)
            else:ax.imshow(val, cmap='viridis',vmin=0,vmax=3 if j==1 else 1,aspect=3/4)
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(col_titles[j],fontsize=10)
            if j==0:ax.set_ylabel(stem,fontsize=10)
    fig.suptitle('Fixed six t02 guide previews — maps are scientific visualizations, not scored reconstruction images',fontsize=15)
    fig.savefig(ROOT/'six_preview_panel.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.4),layout='constrained')
    axes[0].hist([r['raw_normalized_entropy'] for r in rows],bins=14,color='#326c89');axes[0].set_xlabel('Normalized raw 37×37 entropy');axes[0].set_ylabel('Images (of 100)')
    axes[1].hist([r['spearman_aligned_rank_maps'] for r in rows],bins=14,color='#b75f34');axes[1].set_xlabel('Spearman: aligned attention vs magnitude')
    axes[2].scatter([r['raw_coefficient_variation'] for r in rows],[r['raw_top10_percent_mass'] for r in rows],s=13,color='#287367');axes[2].set_xlabel('Raw attention coefficient of variation');axes[2].set_ylabel('Mass in top 10% of raw patches')
    fig.savefig(ROOT/'all100_statistics.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.7),layout='constrained')
    axes[0].imshow(attention_mean,cmap='viridis',vmin=0,vmax=1,aspect=3/4);axes[0].set_title('Mean attention rank · all100');axes[0].set_axis_off()
    axes[1].imshow(magnitude_mean,cmap='viridis',vmin=0,vmax=1,aspect=3/4);axes[1].set_title('Mean magnitude rank · all100');axes[1].set_axis_off()
    axes[2].plot(attention_mean.mean(axis=1),np.linspace(0,1,518),label='Attention',color='#326c89')
    axes[2].plot(magnitude_mean.mean(axis=1),np.linspace(0,1,518),label='Magnitude',color='#b75f34')
    axes[2].set_ylim(1,0);axes[2].set_xlim(0,1);axes[2].set_xlabel('Mean row priority');axes[2].set_ylabel('Relative image height (top→bottom)');axes[2].legend()
    fig.suptitle('Shared image-coordinate patterns can reflect the model, repeated scene composition, or both',fontsize=12)
    fig.savefig(ROOT/'shared_spatial_template.png',dpi=140);plt.close(fig)
    build_report(payload)
    print(json.dumps(dict(status='complete',output=str(ROOT),count=100,aggregate=aggregate),indent=2))


def build_report(p):
    a=p['aggregate'];get=lambda k,s='median':a[k][s]
    lines=['# Independent all-100 t02 global-attention guide audit','',
        'This audit examines guide maps and extraction integrity, not the trained reconstruction or geometric accuracy. All 100 t02 images are observed training inputs by design; the four-view teacher contexts include designated scoring views.','',
        '## What was verified','',
        '- All 100 raw NPZ hashes, every stored cache/index hash and provenance hash, and all 100 canonical input-image hashes match their frozen manifests.',
        '- Each target is first in a deterministic context of four distinct training views. The map uses the final global block (23), four camera-token queries and 16 heads; keys include every patch and special token.',
        '- All maps are finite, nonconstant and in range. Cyclic-shift negative controls are exact shifts of the stored attention map and preserve its full fp16 histogram for every image.',
        '- The recorded real-GPU parity check reports exact native aggregator outputs at layers 0 and 23, unchanged RNG and a frozen teacher. This audit independently reproduces the map coordinate transforms; it does not rerun the pretrained GPU model.',
        '- All 100 coordinate records match official pad geometry. The six fixed preview inputs reproduce the official frozen loader pixel-for-pixel. Original PNG references in this package are exact copies.','',
        '## Raw probabilities are diffuse but not constant','',
        f"Across 100 raw 37×37 target grids, normalized entropy is {get('raw_normalized_entropy','min'):.6f}–{get('raw_normalized_entropy','max'):.6f} (1 denotes uniform). The median coefficient of variation is {get('raw_coefficient_variation'):.4f}; the median largest weight is {get('raw_max_over_mean'):.3f}× the mean. The top 10% of patches receive a median {100*get('raw_top10_percent_mass'):.2f}% of target patch mass, versus about10% for a uniform distribution.",
        '', 'This is measurable spatial contrast rather than machine-epsilon variation. It is also a broad, weakly concentrated distribution. Percentile normalization turns these differences into a full rank range, so a vivid rank heatmap must not be mistaken for strong raw confidence. The raw-density previews use a fixed0–3× valid-region mean scale, without percentile contrast enhancement.',
        '',f"After removing padding, the interpolated density has a median effective-support fraction of {100*get('valid_density_effective_fraction'):.2f}% (entropy perplexity divided by valid pixel count). This calculation describes the map distribution; it is not a fraction of correctly reconstructed surfaces.",
        '', '## Cross-view key positions carry actual attention probability','',
        f"A median {100*get('cross_view_key_mass'):.3f}% of selected camera-query probability goes to keys in other views; {100*get('cross_view_patch_mass'):.3f}% goes specifically to other-view patch keys. The mean total special-token mass is {100*get('special_key_mass','mean'):.3f}%. The largest source-view row-sum error is {get('row_probability_sum_error','max'):.2g}.",
        '', 'Uniform attention over the joint context already assigns75% of its mass to other-view keys. With1369 patch and5 special tokens per view, its other-view patch-key baseline is75%×1369/1374 =74.727%. Thus the observed approximately75% cross-view mass confirms probability on the joint global module’s cross-view positions; it does not demonstrate learned correspondence, useful geometric reasoning, or useful densification. Attention probability alone also omits the contribution and possible cancellation of value vectors. Camera-token query reduction measures destination-key attention, not depth confidence.',
        '', '## Attention and activation magnitude differ','',
        f"Spearman correlation between attention and same-pass feature magnitude on raw37×37 grids has median {get('spearman_raw_attention_magnitude'):.4f}, range {get('spearman_raw_attention_magnitude','min'):.4f} to {get('spearman_raw_attention_magnitude','max'):.4f}. On the aligned stored rank maps, median correlation is {get('spearman_aligned_rank_maps'):.4f}, range {get('spearman_aligned_rank_maps','min'):.4f} to {get('spearman_aligned_rank_maps','max'):.4f}.",
        '', 'The two maps are not interchangeable. Their disagreement does not establish which is a better reconstruction guide. The frozen four-view context and same-pass features control teacher context while changing the signal.',
        '', '## Shared central-band pattern: a further confound to isolate','',
        'Visual inspection of the six fixed previews shows a broad central horizontal high-priority band in attention ranks across different views. The feature-magnitude ranks often emphasize lower foreground regions instead. This shared pattern can reflect model/token-position bias, common building-centered capture composition, or both; these observations do not isolate its cause.',
        '',f"Across all100 images, Pearson correlation between each stored attention percentile map and the mean of the other99 maps has median {get('attention_to_leave_one_out_template_pearson'):.4f}, range {get('attention_to_leave_one_out_template_pearson','min'):.4f} to {get('attention_to_leave_one_out_template_pearson','max'):.4f}. The row-mean spatial profile accounts for a median {100*get('attention_row_profile_variance_fraction'):.2f}% of within-map variance. These are image-coordinate pattern statistics, not cross-view geometry or reconstruction-quality measurements.",
        '', 'A useful future control is the leave-one-out mean attention map multiplied by the current reconstruction error, with the same ranking and zero-error suppression. This preserves the typical spatial prior while removing image-specific attention. The present cyclic-shift control tests placement, but by itself cannot distinguish useful image content from a common center/horizon prior. No cache or active training arm was changed by this audit.',
        '', '## Coordinate placement and numerical reconstruction','',
        'All input images are1008×756. Official pad preprocessing resizes them to518×392 and adds63 white rows above and below. Spatial features live on37×37 patch grids. The extractor first interpolates to518×518, removes exactly those63-row borders, then resizes/ranks the valid region into a518×518 cache in original-image coordinates. The renderer later resamples that cache to its own image dimensions. Cropping the map removes padded guide locations; it does not remove padding’s possible influence on the teacher features.',
        '',f"Independent CPU reconstruction of the rank/cache path gives attention mean absolute error {get('attention_cpu_rebuild_mae','mean'):.3g}, maximum stored-value difference {get('attention_cpu_rebuild_max_error','max'):.3g}; corresponding magnitude errors are {get('magnitude_cpu_rebuild_mae','mean'):.3g} and {get('magnitude_cpu_rebuild_max_error','max'):.3g}. CPU/GPU bilinear interpolation and subsequent near-tie ordering can differ slightly before fp16 storage; these differences are explicitly retained rather than asserted bit-identical.",
        '', '## What still needs testing','',
        'The guide is a declared camera-query definition, not attention rollout, a dedicated saliency head, a relevance guarantee, or a reconstruction result. We have not measured map stability to context order, anchor choice, image perturbations or query/head/layer alternatives. Constant maps would be a clear problem; these maps are nonconstant, but percentile ranks can still amplify diffuse or uncertain evidence. Actual model quality must be judged by the controlled ADC/attention×current-error ablations, both ordinary controls, repeated seeds and per-view images.','',
        '[Interactive preview page](index.html) · [Six-preview panel](six_preview_panel.png) · [All100 statistics](all100_statistics.png) · [Shared spatial template](shared_spatial_template.png) · [Per-image CSV](per_image.csv) · [Machine-readable audit](AUDIT.json)','']
    (ROOT/'REPORT.md').write_text('\n'.join(lines))
    cards=[]
    labels=[('reference','Reference · exact PNG'),('raw_relative','Raw attention / valid mean'),('attention_rank','Attention rank · 0–1'),('magnitude_rank','Magnitude rank · 0–1'),('shifted_rank','Shifted attention · 0–1')]
    for stem in PREVIEWS:
        r=next(x for x in p['rows'] if x['stem']==stem)
        images=''.join(f'<figure><a href="assets/{stem}_{suffix}.png"><img src="assets/{stem}_{suffix}.png" alt="{html.escape(label)} for {stem}"></a><figcaption>{html.escape(label)}</figcaption></figure>' for suffix,label in labels)
        cards.append(f'<section><h2>{stem}</h2><p>Raw entropy {r["raw_normalized_entropy"]:.5f} · CV {r["raw_coefficient_variation"]:.3f} · raw max/mean {r["raw_max_over_mean"]:.2f} · aligned-map Spearman {r["spearman_aligned_rank_maps"]:.3f}</p><div class="grid">{images}</div><p class="small">Map columns use original-image coordinates and are display-stretched to the reference aspect ratio. Fixed raw-density color scale:0–3× valid-region mean; rank color scale:0–1. False colors are scientific map visualizations, not scored renderings.</p></section>')
    stats=[('Raw normalized entropy',get('raw_normalized_entropy')),('Raw CV',get('raw_coefficient_variation')),('Top10% raw patch mass',get('raw_top10_percent_mass')),('Aligned attention/magnitude Spearman',get('spearman_aligned_rank_maps'))]
    stat_html=''.join(f'<div><strong>{v:.4f}</strong><span>{label}<br>median across100 images</span></div>' for label,v in stats)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>t02 genuine global-attention map audit</title><style>body{margin:0;background:#f5f4ed;color:#183b39;font:15px/1.65 system-ui,sans-serif}main{max-width:1450px;padding:40px 30px;margin:auto}h1{font:44px/1.1 Georgia,serif;max-width:950px}h2{font-size:20px;margin-bottom:6px}p{max-width:1100px}.callout{padding:22px;background:#e7ecdf;border-left:4px solid #b75f34}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin:28px 0}.stats div{padding:20px;background:white;border:1px solid #d3d9ca;border-radius:7px}.stats strong{display:block;font:30px Georgia,serif}.stats span{display:block;font-size:12px;color:#5c7064;margin-top:9px}section{padding:30px 0;border-bottom:1px solid #cbd4c4}.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}figure{margin:0;min-width:0}figure img{width:100%;aspect-ratio:4/3;object-fit:fill;display:block;border:1px solid #c6d0bd}figcaption{font-size:12px;margin-top:8px}.small{font-size:12px;color:#596f64}a{color:#226e60;text-underline-offset:3px}.links{display:flex;flex-wrap:wrap;gap:20px}svg{max-width:100%;height:auto}.overview{max-width:1100px;width:100%}.legend{display:flex;align-items:center;gap:12px;font-size:12px}.gradient{width:200px;height:14px;background:linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)}@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}.stats{grid-template-columns:repeat(2,1fr)}}@media(max-width:520px){main{padding:25px 16px}h1{font-size:35px}.grid{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}.stats div{padding:14px}figure img{max-height:350px;object-fit:fill}}</style><main>'''
    page+=f'<p class="small">INDEPENDENT GUIDE AUDIT · {html.escape(p["generated_utc"])}</p><h1>What do the genuine global-attention maps actually look like?</h1><p>All100 t02 guides audited. Six preview identities were fixed by the extraction script before these map outputs were inspected. The reference PNGs below are untouched copies; the colored maps are visualizations of guidance data.</p><div class="callout"><strong>Maps are diffuse but nonconstant, record actual cross-view attention probabilities, and differ from activation magnitude.</strong><p>Percentile ranks amplify modest contrast. These maps alone do not show better geometry or better reconstructed images. Uniform four-view attention already gives75% other-view key mass (74.727% specifically to other-view patch keys), so observed mass near75% does not demonstrate learned geometric reasoning.</p></div><div class="stats">{stat_html}</div>'
    page+='<p class="links"><a href="REPORT.md">Full audit report</a><a href="AUDIT.json">Audit JSON & source hashes</a><a href="per_image.csv">All100 per-image statistics</a><a href="six_preview_panel.png">Full six-view panel</a></p>'
    page+='<h2>Coordinate placement was checked</h2><p>Official preprocessing:1008×756 →518×392 plus63 white rows above and below. We remove those padded rows from the interpolated guide, then rank and resize the valid region into the square cache. Displaying it at4:3 restores the reference image aspect ratio.</p><svg viewBox="0 0 1050 160" role="img" aria-label="Original1008 by756 photo resized and padded, then map unpadded and returned to original image coordinates"><g font-family="sans-serif" font-size="14" fill="#183b39"><rect x="10" y="30" width="170" height="120" fill="#c4d1b8"/><text x="95" y="90" text-anchor="middle">1008×756 original</text><text x="210" y="95">→</text><rect x="250" y="10" width="140" height="140" fill="white" stroke="#b4c2a7"/><rect x="250" y="27" width="140" height="106" fill="#c4d1b8"/><text x="320" y="85" text-anchor="middle">518×392 valid</text><text x="410" y="95">→</text><rect x="450" y="25" width="140" height="110" fill="#82a989"/><text x="520" y="85" text-anchor="middle">remove63+63</text><text x="610" y="95">→</text><rect x="650" y="10" width="140" height="140" fill="#82a989"/><text x="720" y="85" text-anchor="middle">518² cache</text><text x="810" y="95">→</text><rect x="850" y="30" width="170" height="120" fill="#82a989"/><text x="935" y="85" text-anchor="middle">render coordinates</text></g></svg>'
    page+='<div class="legend"><span>Low</span><div class="gradient"></div><span>High · raw0–3×mean; rank0–1</span></div>'+''.join(cards)
    page+=f'<section><h2>A shared central band deserves a stronger control</h2><img class="overview" src="shared_spatial_template.png" alt="Mean attention and magnitude maps over all100 images and their average row profiles"><p>The fixed previews show a central horizontal attention band. Across all100 maps, correlation with the other99-map mean template has median {get("attention_to_leave_one_out_template_pearson"):.3f}; the row profile explains a median {100*get("attention_row_profile_variance_fraction"):.1f}% of map variance. This can reflect a model spatial bias, common centered scene composition, or both.</p><p>A future leave-one-out mean attention map × current-error control would keep that typical spatial prior while removing image-specific attention. A shifted map tests placement, but does not by itself distinguish image-specific content from a shared center/horizon prior. The current cache and training study remain unchanged.</p></section>'
    page+='<section><h2>All100 distributions</h2><img class="overview" src="all100_statistics.png" alt="Histograms of entropy and attention versus magnitude correlation, and scatter of coefficient of variation versus top10percent attention mass"><p>The normalized entropy includes all37×37 target patches, including padded teacher regions. The report separately records valid-region density concentration after padding removal. Neither quantity is a reconstruction-quality metric.</p></section><p class="small">This package audits guide integrity and visualization only. Camera-query attention is not attention rollout, a human-attention map, or a calibrated importance estimate. See the controlled reconstruction experiments for quality outcomes.</p></main></html>'
    (ROOT/'index.html').write_text(page)


if __name__=='__main__':main()
