"""Build a reference-only ROI proposal page; no predictions or attention inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(pack, output):
    if output.exists():
        raise RuntimeError("Preserve existing annotation packages")
    data = json.loads((pack / "transforms.json").read_text())
    targets = set(data["val_filenames"] + data["test_filenames"])
    if targets & set(data["train_filenames"]):
        raise RuntimeError("This page must describe the held-out protocol")
    rows = []
    output.mkdir(parents=True)
    (output / "references").mkdir()
    for split in ["val", "test"]:
        for name in data[split + "_filenames"]:
            source = pack / name
            dest = output / "references" / Path(name).name
            shutil.copy2(source, dest)
            if sha(source) != sha(dest):
                raise RuntimeError("Reference copy mismatch")
            rows.append(dict(stem=Path(name).stem, split="validation" if split == "val" else "reporting",
                             reference="references/" + dest.name, source=str(source), sha256=sha(source)))
    manifest = dict(pack=str(pack), transforms_sha256=sha(pack / "transforms.json"), references=rows,
                    predictions_available=False, attention_available=False, ratings_prefilled=False,
                    annotation_status="empty_proposal_template_not_locked", human_verified=False)
    (output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    script = r'''
const M=MANIFEST, key='fsgr-heldout-roi-proposals-'+M.transforms_sha256;
let saved;try{saved=JSON.parse(localStorage.getItem(key));}catch(e){}
let regions=saved?.regions||[],start=null,drag=null, index=0;
const img=document.querySelector('img'),svg=document.querySelector('svg'),view=document.querySelector('#view');
M.references.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=r.split+' / '+r.stem;view.append(o);});
function persist(){try{localStorage.setItem(key,JSON.stringify({regions}));document.querySelector('#status').textContent='Proposals saved in this browser. Export JSON to share; browser storage does not update the research files.';}catch(e){document.querySelector('#status').textContent='Browser storage unavailable; export JSON to preserve proposals.';}}
function current(){return M.references[index];}
function draw(){svg.replaceChildren();const ref=current();
for(const [i,r] of regions.entries()){if(r.stem!==ref.stem)continue;let q=document.createElementNS('http://www.w3.org/2000/svg','rect');const [x,y,w,h]=r.box_xywh_normalized;q.setAttribute('x',x*1000);q.setAttribute('y',y*1000);q.setAttribute('width',w*1000);q.setAttribute('height',h*1000);q.setAttribute('class','region');svg.append(q);}
document.querySelector('#regions').replaceChildren();regions.forEach((r,i)=>{if(r.stem!==ref.stem)return;let p=document.createElement('p');p.textContent=`${r.category}: ${r.reason||'(reason pending)'}`;let b=document.createElement('button');b.textContent='Remove';b.onclick=()=>{regions.splice(i,1);persist();draw();};p.append(' ',b);document.querySelector('#regions').append(p);});}
function show(){index=Number(view.value);img.src=current().reference;img.alt=current().stem+' reference photograph';draw();}
function point(e){const r=svg.getBoundingClientRect();return [Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),Math.min(1,Math.max(0,(e.clientY-r.top)/r.height))];}
svg.addEventListener('pointerdown',e=>{start=point(e);svg.setPointerCapture(e.pointerId);drag=document.createElementNS('http://www.w3.org/2000/svg','rect');drag.setAttribute('class','region draft');svg.append(drag);});
svg.addEventListener('pointermove',e=>{if(!start)return;const p=point(e);drag.setAttribute('x',Math.min(p[0],start[0])*1000);drag.setAttribute('y',Math.min(p[1],start[1])*1000);drag.setAttribute('width',Math.abs(p[0]-start[0])*1000);drag.setAttribute('height',Math.abs(p[1]-start[1])*1000);});
svg.addEventListener('pointerup',e=>{if(!start)return;const p=point(e),w=Math.abs(p[0]-start[0]),h=Math.abs(p[1]-start[1]);if(w>.005&&h>.005){regions.push({stem:current().stem,split:current().split,reference_sha256:current().sha256,box_xywh_normalized:[Math.min(p[0],start[0]),Math.min(p[1],start[1]),w,h],category:document.querySelector('#category').value,reason:document.querySelector('#reason').value,created_utc:new Date().toISOString()});persist();}start=null;drag=null;draw();});
svg.addEventListener('pointercancel',()=>{start=null;drag=null;draw();});
view.addEventListener('change',show);
document.querySelector('#export').onclick=()=>{const author=document.querySelector('#author').value.trim();const value={schema:'fsgr_reference_roi_proposals_v1',annotation_status:'proposed_not_locked',author:author||null,human_verified:false,exported_utc:new Date().toISOString(),transforms_sha256:M.transforms_sha256,references:M.references,regions};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));a.download='fsgr_heldout_roi_proposals.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);};
show();
'''.replace('MANIFEST', json.dumps(manifest).replace('<', '\\u003c'))
    page = '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FSGR: reference-only important-region proposals</title><style>
body{font:16px/1.5 system-ui;color:#142638;max-width:1150px;padding:20px;margin:auto;background:#f5f7fa}input,select,button{font:inherit;padding:7px;margin:5px;max-width:100%;box-sizing:border-box}#image{position:relative;line-height:0;background:white}img{width:100%;height:auto}svg{position:absolute;inset:0;width:100%;height:100%;touch-action:none}.region{stroke:#fff200;stroke-width:3;fill:#ffdd0020;vector-effect:non-scaling-stroke}.draft{stroke-dasharray:6 4}#status{background:#fff3c9;padding:12px}label{display:inline-block}#reason{width:550px}p{overflow-wrap:anywhere}</style>
<h1>Which structures matter for site reconstruction?</h1>
<p>This page contains reference photographs only. Draw boxes around structures whose correctness matters: for example, building boundaries, windows, doors, facade details, or signs. State why each region matters. Choose regions without consulting method predictions or attention maps. Include difficult content as well as easy content.</p>
<p>These 15 images will be excluded from held-out reconstruction training and teacher guidance. Five are for validation and ten are reserved reporting targets. Exported boxes remain proposals until reviewed and locked before regional comparison.</p>
<label>Image <select id="view"></select></label><br>
<label>Category <select id="category"><option>Building boundary</option><option>Window or door</option><option>Facade detail</option><option>Signage</option><option>Other task structure</option></select></label>
<label>Reason <input id="reason" placeholder="Why does this structure matter?"></label>
<div id="image"><img alt=""><svg viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-label="Draw region rectangles"></svg></div>
<div id="regions"></div><p id="status">No regions are prefilled. Drag on the photograph to propose a region.</p>
<label>Annotator name or identifier <input id="author"></label><button id="export">Export region proposals (JSON)</button>
<p>Drawings are stored locally when supported. Export JSON to preserve and share them. This page does not submit ratings, mark human verification complete, or change experiments.</p>
<script>SCRIPT</script>'''.replace('SCRIPT', script)
    (output / "index.html").write_text(page)
    shutil.copy2(Path(__file__), output / "build_reference_roi_review.py")
    print(json.dumps(dict(output=str(output), references=len(rows), prefilled_regions=0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    build(args.pack.resolve(), args.output.resolve())
