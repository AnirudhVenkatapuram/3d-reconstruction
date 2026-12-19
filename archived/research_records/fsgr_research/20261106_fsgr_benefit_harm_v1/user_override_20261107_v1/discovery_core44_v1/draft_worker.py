"""Fail-closed draft task entrypoint. Not a scientific training runner."""
import argparse,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);p.add_argument('--wave',choices=('core','secondary'),required=True);a=p.parse_args()
m=json.loads((R/(a.wave.upper()+'_MATRIX.json')).read_text())
if m['status']!='DRAFT_NOT_RELEASED' or len(m['rows'])!=(44 if a.wave=='core' else 52) or not 0<=a.index<len(m['rows']):raise RuntimeError('invalid draft manifest')
row=m['rows'][a.index]
if row['index']!=a.index:raise RuntimeError('task mismatch')
for name,digest in m['control_sha256'].items():
 if hashlib.sha256((Path(m['control_dir'])/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('control source changed')
raise RuntimeError('DRAFT ONLY: verified merged real-trainer/map-on runner, final source/data identities, correctness and phase release are not implemented; no training permitted')
