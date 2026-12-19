#!/usr/bin/env python3
"""Merge blinded visual AI annotations; never open keys, metrics or result tables."""
import csv
import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'human_review_harmonized_20261028'
FLAGS = ('blur', 'floaters', 'opacity', 'dynamic', 'specular', 'missingobject')
STATUS = 'canonical_v2_ai_review'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def key(row):
    return row['panel_id'], row['code']


def group(panel):
    fields = panel.split('_')
    return fields[0] + ' / ' + fields[1]


def summarize(rows):
    available = [r for r in rows if r['available']]
    return {
        'rows': len(rows), 'available_reviewed': len(available),
        'unavailable_unrated': len(rows) - len(available),
        'severity': {str(s): sum(r['severity'] == s for r in available) for s in range(4)},
        'native_pairs_inspected': sum(r['native_pair_inspected'] for r in available),
        'flags': {f: {
            'positive': sum(r[f] is True for r in available),
            'negative': sum(r[f] is False for r in available),
            'assessable': sum(r[f] is not None for r in available),
            'unknown': sum(r[f] is None for r in available),
        } for f in FLAGS},
    }


def report(data):
    stats = data['aggregate']
    lines = [
        '# Preliminary blinded AI visual review', '',
        '**AI exploratory annotations; not human verification.** Labels A–F remain blinded and are shuffled independently for each panel. No method identities, keys, metrics or result tables were read for this review or merge.', '',
        f"All {len(data['panels_seen'])} panels were visually inspected: {stats['available_reviewed']} available predictions rated and {stats['unavailable_unrated']} unavailable entries explicitly unrated. Selected native GT/prediction pairs were inspected for {stats['native_pairs_inspected']} available rows; each row records whether this occurred.", '',
        '[Read-only panel browser](index.html) · [AI JSON](ratings_ai.json) · [AI CSV](ratings_ai.csv) · [Completion and hashes](COMPLETION.json) · [Separate blank human review](../human_review_harmonized_20261028/index.html)', '',
        '## Severity by capture and track', '',
        'Severity: 0 = no clear failure; 1 = localized minor failure; 2 = conspicuous but coherent/usable; 3 = dominant severe corruption. Unavailable entries never receive severity 0.', '',
        '| Capture / track | Available | Unavailable | 0 | 1 | 2 | 3 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, s in data['aggregate_by_capture_track'].items():
        lines.append('| ' + ' | '.join(map(str, [name, s['available_reviewed'], s['unavailable_unrated']] + [s['severity'][str(i)] for i in range(4)])) + ' |')
    lines += ['', '## Artifact flags and uncertainty', '',
              'Counts below include available rated predictions only. A null flag is unknown/not assessable, not an absence. Each positive count uses its own assessable denominator; unavailable rows are excluded.', '',
              '| Flag | Positive / assessable | Negative | Unknown |', '|---|---:|---:|---:|']
    for f, s in stats['flags'].items():
        lines.append(f"| {f} | {s['positive']} / {s['assessable']} | {s['negative']} | {s['unknown']} |")
    lines += ['', '## Visual patterns recorded in the comments', '',
        'The annotations repeatedly describe softened masonry, pavement, foliage and glass edges; angular streaks/shards or discrete intrusive blobs; and broad veils that obscure scene detail. Some views retain recognizable facade and curb geometry while fine texture is degraded. Lower-severity comments describe localized softness and edge distortion. Person, vehicle and reflection mismatches are recorded when visible; global corruption frequently makes those categories unknown. These are descriptions of the reviewed images, without causal attribution.', '',
        'Examples below reproduce individual blinded row comments. Their code letters do not identify a method across panels.', '']
    examples = [
        ('t02_reconstruction_100_42_image_000030', 'C'),
        ('t04_heldout_100_42_image_000007', 'E'),
        ('t04_heldout_100_42_image_000056', 'F'),
        ('t04_heldout_100_42_image_000127', 'D'),
    ]
    lookup = {key(r): r for r in data['ratings']}
    for k in examples:
        r = lookup[k]
        lines.append(f"- [{r['panel_id']} / {r['code']}](index.html#{r['panel_id']}), severity {r['severity']}: {r['comments']}")
    lines += ['', '## Scope and integrity', '',
        'Each panel was assigned to one AI review batch. The batches do not supply independent repeated ratings of the same items, so no interrater agreement is estimated. These counts describe this designated panel set and these AI judgments; they do not estimate human-rated prevalence or method-level performance. Codes remain blinded after this merge.', '',
        'The merge validates the exact 480 template (panel, code) rows, 364 available / 116 unavailable entries, all 80 panel SHA-256 values, the source template SHA-256 and embedded summary/manifest SHA-256 values, reviewer provenance, severity ranges and flag types. It preserves comments, confidence and null uncertainty. It performs no automated visual classification or image-similarity scoring.', '',
        f"Source template SHA-256: `{data['template_sha256']}`  ",
        f"Summary SHA-256: `{data['summary_sha256']}`  ",
        f"Manifest SHA-256: `{data['manifest_sha256']}`", '',
        'The original blank human JSON/CSV hashes are verified against INPUTS.json. Original human-package root files are read only and checked for changes during merging. Panel hashes appear in ratings_ai.json and COMPLETION.json; inspected native-pair hashes also appear in ratings_ai.json. The evidence status is `canonical_v2_ai_review`, reviewer_type is `ai`, and human_verified is false at both package and row level. This package cannot satisfy human-review readiness.', '',
        'Rebuild and validate with `python3 merge_reviews.py`. An incomplete batch yields a pending status and no padded or invented merged rows.', '',
    ]
    return '\n'.join(lines)


def browser(data, markdown):
    esc = html.escape
    source = '../human_review_harmonized_20261028'
    stats = data['aggregate']
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>Preliminary blinded AI visual review</title><style>body{font:16px/1.45 system-ui;margin:0;background:#f3f5f7;color:#17232e}header,main{max-width:1500px;margin:auto;padding:22px}header{background:white}h1{font-size:1.65rem}a{color:#125a92}.notice{padding:14px;border:2px solid #bd6a00;background:#fff4dc}nav{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0}.filters{position:sticky;top:0;background:#eef2f5;padding:12px;z-index:1;display:flex;gap:12px;flex-wrap:wrap}select,input{font:inherit;padding:7px}article{background:white;padding:16px;margin:20px 0;scroll-margin-top:85px;border:1px solid #cad2d9}article img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:.9rem}td,th{text-align:left;vertical-align:top;border-bottom:1px solid #d7dde2;padding:9px}th{background:#edf1f5}.unknown{color:#695500}.hash{font:12px ui-monospace;overflow-wrap:anywhere}small{color:#495c6d}.tablewrap{overflow:auto}.sev3{background:#fff0ed}.sev2{background:#fff9df}.sev1{background:#f0f7ed}</style>',
        '<header><h1>Preliminary blinded AI visual review</h1><p class="notice"><strong>AI exploratory annotations — not human verification.</strong> Read-only results. Labels A–F remain blinded and are shuffled per panel. Null flags mean unknown/not assessable.</p>',
        f"<p>{len(data['panels_seen'])} panels · {stats['available_reviewed']} available predictions rated · {stats['unavailable_unrated']} unavailable entries unrated · {stats['native_pairs_inspected']} native pairs inspected</p>",
        f'<nav><a href="{source}/index.html">Separate blank human review</a><a href="REVIEW.md">Review report</a><a href="ratings_ai.json">AI JSON</a><a href="ratings_ai.csv">AI CSV</a><a href="COMPLETION.json">Validation and hashes</a></nav>',
        '<p><small>Severity 0: no clear failure; 1: localized minor; 2: conspicuous but coherent/usable; 3: dominant severe corruption. No method or metric associations and no interrater agreement claims.</small></p></header>',
        '<main><div class="filters"><input id="search" type="search" placeholder="Find panel or comment" aria-label="Search"><select id="group" aria-label="Capture and track"><option value="">All captures / tracks</option>']
    for g in data['aggregate_by_capture_track']:
        parts.append(f'<option>{esc(g)}</option>')
    parts += ['</select><select id="severity" aria-label="Severity"><option value="">Any severity</option><option value="0">Contains severity 0</option><option value="1">Contains severity 1</option><option value="2">Contains severity 2</option><option value="3">Contains severity 3</option></select><span id="count"></span></div>']
    by_panel = {}
    for r in data['ratings']:
        by_panel.setdefault(r['panel_id'], []).append(r)
    for panel, rows in by_panel.items():
        severities = ','.join(str(r['severity']) for r in rows if r['available'])
        parts += [f'<article id="{esc(panel)}" data-group="{esc(group(panel))}" data-severity="{severities}"><h2>{esc(panel)}</h2>',
            f'<a href="{source}/panels/{esc(panel)}.png"><img loading="lazy" src="{source}/panels/{esc(panel)}.png" alt="Blinded reference and A to F predictions for {esc(panel)}"></a>',
            f'<p class="hash">Panel SHA-256: {data["panel_sha256"][panel]}</p>',
            '<div class="tablewrap"><table><thead><tr><th>Code / pair</th><th>Severity</th><th>Flags</th><th>Comment</th><th>Confidence / native inspected</th></tr></thead><tbody>']
        for r in rows:
            if r['available']:
                flags = '; '.join(f'{f}: ' + ('yes' if r[f] is True else 'no' if r[f] is False else 'unknown') for f in FLAGS)
                pair = f'<a href="{source}/pairs/{esc(panel)}_{r["code"]}.png">{r["code"]} · native pair</a>'
                sev = str(r['severity'])
                conf = str(r['confidence']) + ' / ' + ('yes' if r['native_pair_inspected'] else 'no')
            else:
                flags, pair, sev, conf = 'All flags unrated', r['code'], 'Unavailable', 'Unrated / no'
            parts.append(f'<tr class="sev{sev}"><td>{pair}</td><td>{sev}</td><td>{esc(flags)}</td><td>{esc(r["comments"])}</td><td>{esc(conf)}<br><small>{esc(r["reviewer"])}</small></td></tr>')
        parts.append('</tbody></table></div></article>')
    parts.append('''</main><script>const panels=[...document.querySelectorAll('article')];const search=document.getElementById('search'),group=document.getElementById('group'),severity=document.getElementById('severity');function filter(){let n=0;for(const p of panels){const show=(!group.value||p.dataset.group===group.value)&&(!severity.value||p.dataset.severity.split(',').includes(severity.value))&&(!search.value||p.textContent.toLowerCase().includes(search.value.toLowerCase()));p.hidden=!show;if(show)n++;}document.getElementById('count').textContent=n+' panels shown';}for(const el of [search,group,severity])el.addEventListener('input',filter);filter();</script></html>''')
    return '\n'.join(parts)


def main():
    inputs = read(HERE / 'INPUTS.json')
    assignments = read(HERE / 'assignments.json')
    template = read(SOURCE / 'ratings_template.json')
    original_files = {name: sha(SOURCE / name) for name in ('ratings_template.json', 'ratings_template.csv', 'index.html', 'review_status.json')}
    ensure(original_files['ratings_template.json'] == inputs['template_sha256'], 'Original human JSON changed')
    ensure(original_files['ratings_template.csv'] == inputs['original_human_csv_sha256'], 'Original human CSV changed')
    for field in ('summary_sha256', 'manifest_sha256'):
        ensure(template[field] == inputs[field], field + ' differs from input lock')
    expected = {key(r): r for r in template['ratings']}
    panels = list(dict.fromkeys(r['panel_id'] for r in template['ratings']))
    ensure(len(expected) == 480 and len(panels) == 80, 'Unexpected template size')
    ensure(sum(r['available'] for r in template['ratings']) == 364, 'Unexpected availability count')
    ensure(set(panels) == {p for v in assignments.values() for p in v}, 'Assignments do not match template')
    ensure(sum(map(len, assignments.values())) == 80, 'Overlapping assignments')
    ensure(set(inputs['panel_sha256']) == set(panels), 'Input panel hash coverage differs')
    panel_hashes = {p: sha(SOURCE / 'panels' / (p + '.png')) for p in panels}
    ensure(panel_hashes == inputs['panel_sha256'], 'Source panel hashes changed')
    merged, batch_hashes, pending, native_hashes = {}, {}, {}, {}
    for assignment, assigned in assignments.items():
        path = HERE / 'batches' / (assignment + '.json')
        if not path.exists():
            pending[assignment] = {'missing_panels': assigned, 'missing_rows': 6 * len(assigned)}
            continue
        batch = read(path)
        batch_hashes[assignment] = sha(path)
        ensure(batch['assignment'] == assignment, 'Batch assignment mismatch')
        ensure(batch['evidence_status'] == STATUS and batch['reviewer_type'] == 'ai' and batch['human_verified'] is False, 'Invalid batch provenance')
        for field in ('summary_sha256', 'manifest_sha256'):
            ensure(batch[field] == template[field], assignment + ': ' + field + ' mismatch')
        seen = batch['panels_seen']
        ensure(len(seen) == len(set(seen)) and set(seen) <= set(assigned), 'Invalid panels_seen')
        ensure(set(batch['panel_sha256']) == set(seen), 'Batch panel hash coverage differs')
        ensure(all(batch['panel_sha256'][p] == panel_hashes[p] for p in seen), 'Batch panel hash mismatch')
        local_keys = set()
        for r in batch['ratings']:
            k = key(r)
            ensure(k in expected and r['panel_id'] in seen and k not in merged and k not in local_keys, 'Extra or duplicate row: ' + str(k))
            local_keys.add(k)
            ensure(type(r['available']) is bool and r['available'] == expected[k]['available'], 'Availability mismatch')
            ensure(r['reviewer_type'] == 'ai' and r['human_verified'] is False and bool(r['reviewer'].strip()), 'Invalid row provenance')
            ensure(type(r['reviewed']) is bool and type(r['native_pair_inspected']) is bool, 'Invalid reviewed/native boolean')
            ensure(isinstance(r['comments'], str) and bool(r['comments'].strip()), 'Missing comment')
            ensure(all(r[f] is None or type(r[f]) is bool for f in FLAGS), 'Invalid artifact flag')
            if r['available']:
                ensure(r['reviewed'] and type(r['severity']) is int and r['severity'] in range(4), 'Available row not validly rated')
                ensure(r['confidence'] in ('high', 'medium', 'low'), 'Invalid confidence')
                pair = SOURCE / 'pairs' / (r['panel_id'] + '_' + r['code'] + '.png')
                ensure(pair.exists(), 'Missing native pair link')
                if r['native_pair_inspected']:
                    native_hashes[r['panel_id'] + '_' + r['code']] = sha(pair)
            else:
                ensure(not r['reviewed'] and r['severity'] is None and all(r[f] is None for f in FLAGS), 'Unavailable row was rated')
                ensure(not r['native_pair_inspected'], 'Unavailable native pair marked inspected')
            merged[k] = dict(expected[k], **r)
        ensure(local_keys == {(p, c) for p in seen for c in 'ABCDEF'}, 'Seen panel lacks six exact rows')
        missing = [p for p in assigned if p not in seen]
        if missing:
            pending[assignment] = {'missing_panels': missing, 'missing_rows': 6 * len(missing)}
    completion = {'evidence_status': STATUS, 'reviewer_type': 'ai', 'human_verified': False,
        'generated_utc': datetime.now(timezone.utc).isoformat(), 'complete': not pending,
        'source': str(SOURCE), 'source_template_sha256': inputs['template_sha256'],
        'summary_sha256': template['summary_sha256'], 'manifest_sha256': template['manifest_sha256'],
        'panel_sha256': panel_hashes, 'batch_sha256': batch_hashes,
        'original_human_files_observed_sha256': original_files,
        'original_human_json_csv_match_input_lock': True, 'pending': pending,
        'expected_rows': 480, 'present_rows': len(merged),
        'scope': 'Blinded exploratory AI review; no human verification, method decoding, or interrater agreement inference.'}
    if pending:
        completion['status'] = 'pending_batches'
        write_json(HERE / 'COMPLETION.json', completion)
        print(json.dumps({'status': 'pending_batches', 'rows': len(merged), 'pending': pending}, indent=2))
        return
    ensure(set(merged) == set(expected), 'Merged row coverage differs from exact template')
    rows = [merged[key(r)] for r in template['ratings']]
    aggregate = summarize(rows)
    ensure(aggregate['available_reviewed'] == 364 and aggregate['unavailable_unrated'] == 116, 'Final availability counts differ')
    data = {k: v for k, v in template.items() if k != 'ratings'}
    data.update(package='paper1_blinded_ai_visual_review', evidence_status=STATUS,
        reviewer_type='ai', human_verified=False, template_sha256=inputs['template_sha256'],
        review_scope_note=completion['scope'], panels_seen=panels, panel_sha256=panel_hashes,
        inspected_native_pair_sha256=native_hashes, batch_sha256=batch_hashes,
        aggregate=aggregate, aggregate_by_capture_track={g: summarize([r for r in rows if group(r['panel_id']) == g]) for g in sorted({group(p) for p in panels})}, ratings=rows)
    write_json(HERE / 'ratings_ai.json', data)
    fieldnames = list(template['ratings'][0])
    for r in rows:
        fieldnames += [f for f in r if f not in fieldnames]
    with (HERE / 'ratings_ai.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    markdown = report(data)
    (HERE / 'REVIEW.md').write_text(markdown)
    (HERE / 'index.html').write_text(browser(data, markdown))
    ensure(original_files == {name: sha(SOURCE / name) for name in original_files}, 'Human package changed during merge')
    completion.update(status='complete_ai_review_only', aggregate=aggregate,
        aggregate_by_capture_track=data['aggregate_by_capture_track'],
        original_human_files_unchanged_during_merge=True,
        outputs_sha256={name: sha(HERE / name) for name in ('merge_reviews.py', 'ratings_ai.json', 'ratings_ai.csv', 'REVIEW.md', 'index.html')})
    write_json(HERE / 'COMPLETION.json', completion)
    print(json.dumps({'status': completion['status'], 'panels': len(panels), **aggregate}, indent=2))


if __name__ == '__main__':
    main()
