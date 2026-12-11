"""Exact training-map overlays and reference-only detail proxies, all85 images."""
import argparse,hashlib,json,statistics
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from fsgr.research.shift_diagnostics import detail_proxy

read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(path):
    p=read(path);stage=Path(p['stage']);out=stage/'map_audit'
    if out.exists():raise RuntimeError('Preserve existing map audit')
    for name,digest in p['input_sha256'].items():
        if sha(name)!=digest:raise RuntimeError('Input changed '+name)
    if sha(__file__)!=p['scripts']['analyze_shift_maps.py']:raise RuntimeError('Map script changed')
    torch.set_num_threads(4);out.mkdir();(out/'images').mkdir();(out/'panels').mkdir()
    data=read(Path(p['pack'])/'transforms.json');frames={Path(f['file_path']).stem:f for f in data['frames']}
    names=[Path(f).stem for f in data['train_filenames']]
    assert len(names)==85 and not set(names)&set(p['validation_stems'])
    shifted=Path(p['shifted_cache']);aligned=Path(p['aligned_cache']);pro=read(shifted/'provenance.json')
    rows=[];font=ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf',14)
    def image(array):return Image.fromarray(np.uint8(np.clip(array,0,255)))
    for stem in names:
        reference=Path(p['pack'])/frames[stem]['file_path'];rgb=np.asarray(Image.open(reference).convert('RGB'));h,w=rgb.shape[:2]
        with np.load(aligned/(stem+'.npz')) as z:a=z['saliency'].astype(np.float32)
        with np.load(shifted/(stem+'.npz')) as z:s=z['saliency'].astype(np.float32)
        offset=pro['cyclic_shifts'][stem]
        assert np.array_equal(np.roll(a,offset,axis=(0,1)),s)
        def resize(v):return F.interpolate(torch.from_numpy(v)[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy()
        aa,ss=resize(a),resize(s);edge=detail_proxy(rgb)
        stats={}
        high=edge>=np.quantile(edge,.9)
        for name,m in [('aligned',aa),('shifted',ss)]:
            stats[name]=dict(weighted_edge_strength=float((m*edge).sum()/m.sum()),
                edge_strength_ratio_to_uniform=float((m*edge).sum()/m.sum()/max(float(edge.mean()),1e-12)),
                priority_mass_on_top10pct_reference_edges=float(m[high].sum()/m.sum()))
        maps={'reference':rgb,'aligned':.5*rgb+.5*colormaps['inferno'](aa)[...,:3]*255,
              'shifted':.5*rgb+.5*colormaps['inferno'](ss)[...,:3]*255,
              'delta':.5*rgb+.5*colormaps['coolwarm']((ss-aa+1)/2)[...,:3]*255,
              'detail':np.repeat(np.clip(edge/max(float(np.quantile(edge,.99)),1e-6),0,1)[...,None],3,axis=2)*255}
        panel=Image.new('RGB',(5*340,295),'#f5f7fa');draw=ImageDraw.Draw(panel)
        for i,(kind,values) in enumerate(maps.items()):
            im=image(values);im.save(out/'images'/f'{stem}_{kind}.png');im.thumbnail((330,250));panel.paste(im,(i*340+5,40))
            draw.text((i*340+5,8),stem+' '+kind,font=font,fill='black')
        panel.save(out/'panels'/(stem+'.png'))
        rows.append(dict(stem=stem,shift_dy_dx=offset,reference_sha256=sha(reference),aligned_sha256=sha(aligned/(stem+'.npz')),
            shifted_sha256=sha(shifted/(stem+'.npz')),detail_stats=stats))
    centers={s:np.array(f['transform_matrix'],float)[:3,3] for s,f in frames.items()}
    forwards={s:-np.array(f['transform_matrix'],float)[:3,2] for s,f in frames.items()}
    neighbors={}
    for val in p['validation_stems']:
        near=sorted(names,key=lambda s:np.linalg.norm(centers[s]-centers[val]))[:6]
        neighbors[val]=[dict(stem=s,center_distance_pose_units=float(np.linalg.norm(centers[s]-centers[val])),
            forward_angle_degrees=float(np.degrees(np.arccos(np.clip(np.dot(forwards[s],forwards[val])/(np.linalg.norm(forwards[s])*np.linalg.norm(forwards[val])),-1,1))))) for s in near]
    result=dict(rows=rows,training_images=85,neighbors=neighbors,neighbor_rule='Six nearest training camera centers; pose units, not asserted meters; angles reported separately',
        summary=dict(median_aligned_edge_ratio=statistics.median(r['detail_stats']['aligned']['edge_strength_ratio_to_uniform'] for r in rows),
            median_shifted_edge_ratio=statistics.median(r['detail_stats']['shifted']['edge_strength_ratio_to_uniform'] for r in rows),
            images_shift_has_higher_edge_overlap=sum(r['detail_stats']['shifted']['weighted_edge_strength']>r['detail_stats']['aligned']['weighted_edge_strength'] for r in rows)),
        heldout_teacher_maps_generated=False,human_importance_claim=False,detail_definition='Reference luminance finite-difference magnitude; can respond to texture, vegetation, people and edges',
        plan_sha256=sha(path),reporting_test_scored=False)
    (out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    options=''.join('<option>'+s+'</option>' for s in names)
    page='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Where did the attention move?</title><style>body{font:16px system-ui;max-width:1600px;margin:auto;padding:20px;color:#183047}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px}figure{margin:0}img{width:100%}select{font:inherit;padding:6px}</style><h1>Aligned versus shifted maps on every training image</h1><p>All85 training photographs, identical map values, deterministic cyclic translation. Photograph and camera stay fixed. Inferno shows guide ranks from0 to1, not calibrated importance. Difference: red means increased shifted weight, blue decreased. Reference-edge strength is a texture/edge proxy, not human importance. All overlays use50% opacity.</p><label>Training view<select id="view">OPTIONS</select></label><div class="grid" id="grid"></div><p>View055 has no teacher map: it was held out. Its six nearest training-camera centers are NEIGHBORS. This does not guarantee visibility of the same surface.</p><p><a href="RESULTS.json">All per-image statistics and neighbors for every validation view</a></p><script>const V=document.querySelector('#view'),G=document.querySelector('#grid');function show(){G.replaceChildren();for(let k of ['reference','aligned','shifted','delta','detail']){let f=document.createElement('figure'),a=document.createElement('a'),im=document.createElement('img'),c=document.createElement('figcaption');a.href='images/'+V.value+'_'+k+'.png';im.src=a.href;im.alt=k;c.textContent=k;f.append(c,a);a.append(im);G.append(f)}}V.addEventListener('change',show);show();</script>'''
    page=page.replace('OPTIONS',options).replace('NEIGHBORS',', '.join(r['stem'] for r in neighbors['image_000055']))
    (out/'index.html').write_text(page);print(json.dumps(result['summary']))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--plan',type=Path,required=True);run(a.parse_args().plan)
