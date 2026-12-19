from pathlib import Path
import csv,hashlib,html,json,os
from PIL import Image,ImageDraw,ImageFont
import matplotlib
out=Path(__file__).resolve().parent
root=out.parent
font=ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'),15)
rows=[];provenance={};blocks=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for protocol in ['reconstruction','heldout']:
 run=root/f'20261027_wriva_free_space_{protocol}_v1'
 arms=['disabled','free_0001','free_001'];data={a:json.loads((run/a/'validation/metrics_dreamsim.json').read_text()) for a in arms}
 for a in arms:provenance[str(run/a/'validation/metrics_dreamsim.json')]=sha(run/a/'validation/metrics_dreamsim.json')
 names=sorted(x['image_stem']for x in data['disabled']['per_image']);canvas=Image.new('RGB',(1600,len(names)*330),'#ffffff');draw=ImageDraw.Draw(canvas)
 for i,stem in enumerate(names):
  cells=[('Reference',run/'disabled/validation/pairs'/f'gt_{stem}.png')]
  gt=next(r for r in data['disabled']['per_image']if r['image_stem']==stem)
  if sha(cells[0][1])!=gt['ground_truth_sha256']:raise RuntimeError('GT changed')
  for a in arms:
   row=next(r for r in data[a]['per_image']if r['image_stem']==stem)
   p=run/a/'validation/pairs'/f'pred_{stem}.png'
   if row['ground_truth_sha256']!=gt['ground_truth_sha256'] or sha(p)!=row['prediction_sha256']:raise RuntimeError('Pair changed')
   cells.append((f"{a}  DreamSim={row['dreamsim']:.4f}",p));rows.append(dict(protocol=protocol,arm=a,**{k:row[k]for k in ['image_stem','dreamsim','psnr','ssim','lpips']}))
  for j,(label,p) in enumerate(cells):
   im=Image.open(p).convert('RGB');im.thumbnail((398,298));canvas.paste(im,(j*400,i*330+30));draw.text((j*400+5,i*330+4),label,font=font,fill='black')
  blocks.append('<section><h3>'+html.escape(protocol+' '+stem)+'</h3><div class="grid">'+''.join('<figure><figcaption>'+html.escape(label)+'</figcaption><a href="'+html.escape(os.path.relpath(p,out))+'"><img loading="lazy" src="'+html.escape(os.path.relpath(p,out))+'"></a></figure>' for label,p in cells)+'</div></section>')
 canvas.save(out/f'{protocol}_all_validation.png')
with (out/'per_view.csv').open('w')as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(out/'provenance.json').write_text(json.dumps(dict(metric_sha256=provenance,builder_sha256=sha(Path(__file__)),reporting_test_scored=False,human_ratings_received=False),indent=2)+'\n')
(out/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Empty-space validation diagnostics</title><style>body{font:16px system-ui;margin:24px}.grid{display:grid;grid-template-columns:repeat(4,minmax(250px,1fr));gap:8px;overflow:auto}figure{margin:0}img{width:100%}section{margin-bottom:30px}</style><h1>Empty-space training: all validation views</h1><p>Unblinded diagnostic comparison; these are not human ratings. Dense reconstruction includes evaluation images in training by design. Held-out images are excluded from student and teacher. All three arms share initial tensors, but did not share a saved warmup state. Reconstruction uses A6000; held-out uses A40. Click an image for the unchanged scored PNG.</p>'+''.join(blocks)+'</html>')
print(out/'index.html')
