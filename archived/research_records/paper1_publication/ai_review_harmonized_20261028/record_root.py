"""Transcribe manually inspected visual ratings; never derive ratings from metrics."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone
out=Path(__file__).resolve().parent;src=out.parent/'human_review_harmonized_20261028'
template=json.loads((src/'ratings_template.json').read_text());tags=['blur','floaters','opacity','dynamic','specular','missingobject'];letters=dict(zip('bfodsm',tags))
def record(panel_id,notes,native=()):
 path=out/'batches/root.json';data=json.loads(path.read_text())if path.exists()else dict(evidence_status='canonical_v2_ai_review',reviewer_type='ai',human_verified=False,assignment='root',summary_sha256=template['summary_sha256'],manifest_sha256=template['manifest_sha256'],panels_seen=[],panel_sha256={},ratings=[])
 expected=[r for r in template['ratings']if r['panel_id']==panel_id]
 if not expected:raise ValueError('Unknown panel')
 if set(notes)!={r['code']for r in expected if r['available']}:raise ValueError('Available-code mismatch')
 data['ratings']=[r for r in data['ratings']if r['panel_id']!=panel_id]
 for r in expected:
  row=dict(r,reviewer='Codex AI reviewer / root',reviewer_type='ai',human_verified=False,native_pair_inspected=r['code']in native,confidence=None)
  if r['available']:
   severity,flags,unknown,comment,confidence=notes[r['code']];row.update(reviewed=True,severity=severity,comments=comment,confidence=confidence)
   for letter,tag in letters.items():row[tag]=None if letter in unknown else letter in flags
  else:row['comments']='Unavailable calibration target; not visually rated.'
  data['ratings'].append(row)
 data['panels_seen']=sorted(set(data['panels_seen']+[panel_id]));data['panel_sha256'][panel_id]=hashlib.sha256((src/'panels'/f'{panel_id}.png').read_bytes()).hexdigest();data['updated_utc']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(data,indent=2)+'\n')
