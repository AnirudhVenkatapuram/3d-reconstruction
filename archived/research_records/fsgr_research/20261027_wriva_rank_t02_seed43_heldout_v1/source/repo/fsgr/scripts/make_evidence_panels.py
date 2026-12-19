"""Make blinded validation panels from unchanged, checksum-verified PNG pairs."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import random
import shutil


def make_panels(run):
    spec = json.loads((run / "spec.json").read_text())
    dirs = {arm:Path(spec.get("reference_arms", {}).get(arm, run / arm)) for arm in spec["arms"]}
    methods = {"frozen_base": dirs["stock"] / "base_validation"}
    methods.update({name:directory / "final_validation" for name,directory in dirs.items()})
    baseline = json.loads((methods["frozen_base"] / "metrics_dreamsim.json").read_text())
    rows = {x["image_stem"]:x for x in baseline["per_image"]}
    ordered = list(methods)
    random.Random(20261027).shuffle(ordered)
    key = {chr(65+i):name for i,name in enumerate(ordered)}
    out = run / "human_review"
    (out / "images").mkdir(parents=True, exist_ok=True)
    blocks = []
    for stem in sorted(rows):
        gt_source = methods["frozen_base"] / "pairs" / f"gt_{stem}.png"
        if hashlib.sha256(gt_source.read_bytes()).hexdigest() != rows[stem]["ground_truth_sha256"]:
            raise RuntimeError("Ground-truth pair changed")
        shutil.copy2(gt_source, out / "images" / f"gt_{stem}.png")
        cells = [f'<figure><figcaption>Reference — {html.escape(stem)}</figcaption><a href="images/gt_{stem}.png"><img src="images/gt_{stem}.png"></a></figure>']
        for label, name in key.items():
            method = methods[name]
            metrics = json.loads((method / "metrics_dreamsim.json").read_text())
            row = next(x for x in metrics["per_image"] if x["image_stem"] == stem)
            if row["ground_truth_sha256"] != rows[stem]["ground_truth_sha256"]:
                raise RuntimeError("Methods use different ground-truth pixels")
            source = method / "pairs" / f"pred_{stem}.png"
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["prediction_sha256"]:
                raise RuntimeError("Prediction changed after scoring")
            filename = f"{label}_{stem}.png"
            shutil.copy2(source, out / "images" / filename)
            options = '<option value="">Unrated</option>' + ''.join(f'<option value="{i}">{i}</option>' for i in range(4))
            cells.append(f'<figure><figcaption>Prediction {label}</figcaption><a href="images/{filename}"><img src="images/{filename}"></a>'
                         f'<label>Failure severity <select data-view="{stem}" data-label="{label}">{options}</select></label>'
                         f'<textarea data-view="{stem}" data-label="{label}" placeholder="Visible issues: blur, streaks, haze, missing structure, people, reflections…"></textarea></figure>')
        blocks.append(f'<section><h2>{html.escape(stem)}</h2><div class="grid">' + ''.join(cells) + '</div></section>')
    document = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>Blinded FSGR validation review</title>
<style>body{font:16px system-ui;margin:24px;background:#f6f6f6;color:#222}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px}figure{margin:0;padding:12px;background:white}img{width:100%}figcaption{font-weight:600;margin-bottom:8px}textarea{display:block;width:95%;height:55px;margin-top:8px}section{margin-bottom:40px}button{padding:10px}p{max-width:1000px}</style>
<h1>Blinded validation review</h1><p>These are validation views; training overlap depends on the experiment protocol and is recorded in training.json. Predictions are anonymized; the same letter identifies the same method across views. Click any image for original resolution. Severity: 0 = no clear failure, 1 = mild, 2 = moderate, 3 = severe. Judge visible fidelity to the reference, especially facade detail, pavement streaks, glass and people. No human ratings have been supplied automatically.</p>
<p>Ratings stay in this browser until you download them. Download the JSON to preserve your review.</p><button onclick="downloadRatings()">Download ratings JSON</button>
''' + ''.join(blocks) + '''<script>
function downloadRatings(){const ratings=[...document.querySelectorAll('select')].filter(x=>x.value!=='').map(x=>({image:x.dataset.view,prediction:x.dataset.label,severity:Number(x.value),notes:document.querySelector(`textarea[data-view="${x.dataset.view}"][data-label="${x.dataset.label}"]`).value}));const blob=new Blob([JSON.stringify({created:new Date().toISOString(),ratings},null,2)],{type:'application/json'});const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='fsgr_validation_ratings.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);}
</script></html>'''
    (out / "index.html").write_text(document)
    (out / "key.json").write_text(json.dumps(key, indent=2) + "\n")
    return str(out / "index.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    print(make_panels(p.parse_args().run_dir))
