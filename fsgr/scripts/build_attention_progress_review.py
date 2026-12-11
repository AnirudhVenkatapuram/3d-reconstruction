"""Create a dated, read-only quality snapshot of the frozen attention study.

Copies exact scored PNGs. Never changes training inputs, frozen plans, checkpoints,
or selection rules. Partial snapshots do not promote a method or a seed.
"""
import argparse
import datetime as dt
import hashlib
import html
import json
from pathlib import Path
import shutil


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(stage, output):
    if output.exists():
        raise RuntimeError("Preserve existing dated snapshots; choose a new output")
    plan_path = stage / "PLAN.json"
    plan = read(plan_path)
    receipt = read(stage / "execution.json")
    if digest(plan_path) != receipt["plan_sha256"]:
        raise RuntimeError("Frozen plan identity changed")
    rows, inputs, images, references = [], [], {}, {}
    for task in plan["tasks"]:
        root = Path(task["case"]) / task["arm"]
        row = {"seed": task["seed"], "arm": task["arm"], "status": "pending"}
        failures = [p for p in root.glob("*FAILURE.json") if p.is_file()]
        if failures:
            row.update(status="failure", failures={p.name: read(p) for p in failures})
        audit_path = root / "component_audit.json"
        metric_path = root / "validation/metrics_dreamsim.json"
        if audit_path.is_file() and metric_path.is_file():
            audit, metric = read(audit_path), read(metric_path)
            if audit["iterations"] != 30000 or audit["status"] != "passed":
                raise RuntimeError("Unexpected endpoint")
            if metric["num_images"] != 5 or metric["reporting_test_scored"]:
                raise RuntimeError("Unexpected evaluation targets")
            row.update(status="complete_with_failure" if failures else "complete",
                       aggregate=metric["aggregate"], per_image=metric["per_image"],
                       gaussians=audit["final_gaussians"], seconds=audit["seconds"])
            for p in [audit_path, metric_path]:
                inputs.append({"path": str(p), "sha256": digest(p)})
            for v in metric["per_image"]:
                stem = v["image_stem"]
                gt = root / "validation/pairs" / f"gt_{stem}.png"
                pred = root / "validation/pairs" / f"pred_{stem}.png"
                if digest(gt) != v["ground_truth_sha256"] or digest(pred) != v["prediction_sha256"]:
                    raise RuntimeError("Scored-image hash mismatch")
                if stem in references and digest(references[stem]) != digest(gt):
                    raise RuntimeError("Reference pixels differ across arms")
                references[stem] = gt
                images[f'{task["seed"]}/{task["arm"]}/{stem}'] = pred
        rows.append(row)
    output.mkdir(parents=True)
    for key, src in images.items():
        dest = output / "images" / (key + ".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        if digest(dest) != digest(src):
            raise RuntimeError("Image-copy mismatch")
    for stem, src in references.items():
        dest = output / "images" / ("gt_" + stem + ".png")
        shutil.copy2(src, dest)
    complete = [r for r in rows if r["status"] == "complete"]
    pairs = []
    for seed in plan["cases"]:
        by_arm = {r["arm"]: r for r in complete if r["seed"] == int(seed)}
        if "attention_error_adc" in by_arm:
            candidate = by_arm["attention_error_adc"]
            for name in ["error_adc", "native", "disabled", "shifted_attention_error_adc"]:
                if name not in by_arm:
                    continue
                control = by_arm[name]
                reference = {v["image_stem"]: v["dreamsim"] for v in control["per_image"]}
                delta = [{"stem": v["image_stem"], "delta": v["dreamsim"] - reference[v["image_stem"]]}
                         for v in candidate["per_image"]]
                pairs.append({"seed": int(seed), "candidate": candidate["arm"], "control": name,
                              "mean_delta": candidate["aggregate"]["dreamsim"] - control["aggregate"]["dreamsim"],
                              "per_view": delta})
    result = dict(built_utc=dt.datetime.now(dt.timezone.utc).isoformat(), stage=str(stage),
                  plan_sha256=digest(plan_path), completed=len(complete), expected=len(rows), rows=rows,
                  paired_primary_candidate=pairs, input_hashes=inputs,
                  targets_in_training=True, target_assisted_teacher=True, reporting_test_scored=False,
                  quality_stopping=False, automatic_method_promotion=False, significance_claim=False,
                  note="Dated snapshot, not a live dashboard. Five correlated recreation views at one capture.")
    (output / "SNAPSHOT.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Genuine attention: dated progress review", "", result["built_utc"], "",
             f"Completed endpoints: **{len(complete)}/{len(rows)}**. All100 t02 images, including these five scoring targets, are in student training and eligible teacher contexts.",
             "This measures observed-view recreation. Feature loss is disabled to isolate attention. Reporting targets have not been scored.", "",
             "| Seed | Arm | DreamSim ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians | Training seconds |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["status"] == "complete":
            m = r["aggregate"]
            lines.append(f'| {r["seed"]} | {r["arm"]} | {m["dreamsim"]:.6f} | {m["psnr"]:.3f} | {m["ssim"]:.4f} | {m["lpips"]:.4f} | {r["gaussians"]:,} | {r["seconds"]:.1f} |')
        else:
            lines.append(f'| {r["seed"]} | {r["arm"]} | {r["status"]} | | | | | |')
    lines += ["", "Primary candidate comparisons (negative favors attention × error):", ""]
    for p in pairs:
        lines.append(f'- Seed {p["seed"]}, versus `{p["control"]}`: ΔDreamSim {p["mean_delta"]:+.6f}; per-view deltas retained in SNAPSHOT.json.')
    lines += ["", "No method is selected from a partial cohort. Inspect all seeds and error-only/shifted controls before a feature-alignment follow-up.",
              "Native and guidance-disabled runs can diverge substantially despite matched initialization; a single lucky seed is not evidence for the guide.",
              "The viewer includes all five validation-designated targets and every completed arm, with missing endpoints explicit. Images are exact copies of scored PNGs; no enhancement or metric-ranked crop."]
    (output / "FINDINGS.md").write_text("\n".join(lines) + "\n")
    safe = json.dumps(result).replace("<", "\\u003c")
    options = ''.join(f'<option>{html.escape(s)}</option>' for s in sorted(references))
    table = ''.join('<tr><td>' + '</td><td>'.join(map(html.escape, line.split('|')[1:-1])) + '</td></tr>'
                    for line in lines if line.startswith('| ') and not line.startswith('| Seed'))
    doc = '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FSGR genuine attention — progress snapshot</title><style>
body{font:16px/1.5 system-ui;max-width:1450px;margin:auto;padding:24px;color:#152638;background:#f3f6f9}
select{font:inherit;margin:8px;padding:6px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:15px}
figure{margin:0;background:white;padding:10px;border-radius:10px}img{width:100%;height:auto}figcaption{font-size:14px}
table{border-collapse:collapse;background:white;width:100%}td,th{padding:7px;text-align:left;border-bottom:1px solid #ddd}
.scroll{overflow:auto}.notice{padding:14px;background:#fff2cf}a{color:#07598d}</style>
<h1>Does actual VGGT attention help Gaussian reconstruction?</h1>
<p id="status"></p><p class="notice">This is a dated progress snapshot. All 100 photographs—including the scoring targets—were used in reconstruction training. These results measure recreation of observed images. They do not show unseen-view or sparse-view generalization. Feature loss is off in this phase.</p>
<p>Lower DreamSim/LPIPS and higher PSNR/SSIM mean closer image agreement. More Gaussians mean more representation capacity; they are not automatically an improvement. Compare attention × error with error only first, then native and shifted attention. No method is selected from partial results.</p>
<p>View <select id="view">OPTIONS</select>Seed <select id="seed"><option>42</option><option>43</option><option>44</option></select></p>
<div class="grid" id="panels"></div><h2>All planned endpoints</h2><div class="scroll"><table><thead><tr><th>Seed</th><th>Arm</th><th>DreamSim ↓</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>Gaussians</th><th>Training seconds</th></tr></thead><tbody>TABLE</tbody></table></div>
<p>Exact scored PNG copies, all five target views, all completed arms. Pending endpoints remain visible. Views are correlated, and three seeds at one capture do not establish statistical significance or generality. See <a href="FINDINGS.md">findings</a> and <a href="SNAPSHOT.json">provenance and per-view results</a>.</p>
<script>const D=DATA;document.querySelector('#status').textContent=`${D.built_utc}: ${D.completed}/${D.expected} endpoints complete. Snapshot does not update automatically.`;
const V=document.querySelector('#view'), S=document.querySelector('#seed'), P=document.querySelector('#panels');
function show(){P.replaceChildren();const stem=V.value,seed=Number(S.value);let f=document.createElement('figure');f.innerHTML=`<img src="images/gt_${stem}.png" alt="Reference photograph"><figcaption>Reference: ${stem}</figcaption>`;P.append(f);
for(const r of D.rows.filter(r=>r.seed===seed)){let f=document.createElement('figure'),c=document.createElement('figcaption');c.textContent=r.arm+' — '+r.status;
if(r.status==='complete'){let im=document.createElement('img');im.src=`images/${seed}/${r.arm}/${stem}.png`;im.alt=r.arm+' '+stem;f.append(im);const v=r.per_image.find(v=>v.image_stem===stem);c.textContent+=` — DreamSim ${v.dreamsim.toFixed(5)}`;}f.append(c);P.append(f);}}
V.addEventListener('change',show);S.addEventListener('change',show);show();</script>'''
    (output / "index.html").write_text(doc.replace('OPTIONS', options).replace('TABLE', table).replace('DATA', safe))
    shutil.copy2(Path(__file__), output / "build_review.py")
    print(json.dumps({"output": str(output), "completed": len(complete), "expected": len(rows),
                      "copied_predictions": len(images), "copied_references": len(references)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    build(args.stage.resolve(), args.output.resolve())
