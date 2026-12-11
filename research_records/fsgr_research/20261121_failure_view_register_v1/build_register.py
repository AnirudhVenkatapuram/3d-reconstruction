"""Record AI symptom observations from historical baseline/reference panels only."""
from pathlib import Path
import json,csv,hashlib,datetime,math
from PIL import Image
ROOT=Path(__file__).resolve().parent
DATA=[
 ('t02',20,'blur','Foreground grass and planting bed lose fine structure',[.05,.48,.85,.98],'Recover reference-aligned plant detail without high-contrast streaks.'),
 ('t02',20,'blur','Building lettering loses stroke detail',[.78,0,1,.20],'Recover actual letter strokes; invented sharp text is not repair.'),
 ('t02',50,'dynamic_ghost','Reference pedestrian is absent in prediction',[.46,.28,.59,.65],'Report target conflict: static-background recovery need not reconstruct a transient person.'),
 ('t02',50,'floaters','Planting bed and walkway contain fragments and smear',[.10,.65,.98,1],'Reduce fragments and preserve bed/walkway boundary.'),
 ('t02',55,'floaters','Directional asphalt streaks and fragments below/left of foreground person',[.02,.52,.80,.99],'Recover asphalt without erasing person or curb.'),
 ('t02',61,'sky_ground','Bright shards contaminate sky above roof',[0,0,1,.38],'Remove false sky fragments while preserving roof edge and clouds.'),
 ('t02',61,'foreground_hard','Parking surface becomes crystalline texture',[.02,.53,.99,.99],'Recover asphalt and parking markings, not just smooth the crop.'),
 ('t02',76,'blur','Entrance lettering and bicycle structure lose detail',[.17,0,.97,.68],'Recover text/bicycle edges without spurious texture.'),
 ('t04',6,'floaters','Dense shards obscure tree, sky and facade',[.05,.01,.98,.72],'Expose correct tree/facade contours with fewer spurious fragments.'),
 ('t04',43,'blur','Entrance door frames and facade edges are smeared',[.15,.34,.98,.71],'Recover door/column positions and sharp edges.'),
 ('t04',43,'sky_ground','Dark band and debris above roof',[0,.05,1,.40],'Restore sky without moving roofline.'),
 ('t04',45,'foreground_hard','MP4 plaque and facade/window/roof boundaries displaced or lost',[.03,.14,.59,.65],'Recover plaque and straight building edges at reference locations.'),
 ('t04',78,'opacity_artifacts','Dark blob and broad bright haze in sky',[.03,0,.98,.52],'Reduce false blob; preserve sun/sky. Opacity cause is unverified.'),
 ('t04',87,'floaters','Shards/bands cross tree and building',[.02,.03,.99,.98],'Recover tree trunk/branches and facade without occluding bands.'),
 ('t04',89,'foreground_hard','Roof and facade smear into broad slanted streaks',[.15,.16,.99,.74],'Restore straight roof/window boundaries at reference positions.'),
 ('t04',156,'foreground_hard','Yellow bollard row and loading-area boundaries break into fragments',[.05,.22,.81,.64],'Recover reference bollards and pavement layout; deletion is not repair.'),
 ('t04',159,'control','Pole and much of parking geometry remain recognizable',[.02,.05,.40,.99],'Preserve pole continuity and parking lines; lower-damage, not artifact-free.'),
 ('t04',159,'sky_ground','Dark band crosses clear sky',[.03,.30,.98,.59],'Remove false band while preserving distant building outline.'),
 ('t04',170,'foreground_hard','Foliage-like content replaces reference bare-tree structure',[.22,0,.83,.68],'Recover reference-visible branches and car/facade contours; audit temporal consistency separately.'),
 ('t04',184,'opacity_artifacts','Broad translucent-looking blobs obscure parking lot/markings',[.01,.02,.99,.98],'Recover parking-line positions and asphalt; transmittance cause is unverified.'),
 ('t04',190,'foreground_hard','Facade/windows smear; foreground becomes obscured',[.12,.18,.98,.88],'Recover window/roof/curb positions with less smear.'),
 ('t04',221,'floaters','Fragments/smear obscure tree, curved curb and pavement',[.05,.03,.98,.97],'Recover trunk, curb and pavement layout without false texture.'),
 ('t04',222,'control','Facade/window row relatively preserved',[.13,.33,.99,.77],'Preserve window/column edges; lower-damage, not artifact-free.'),
 ('t04',222,'sky_ground','Spurious bright patches in sky',[0,0,1,.37],'Suppress false patches while retaining clouds and roof.'),
 ('t04',244,'floaters','Dense high-contrast shards obscure wall/windows/foreground',[.22,0,.99,.98],'Recover correct wall/window outlines and foreground content.'),
 ('t04',296,'control','Parking stripes and long facade remain recognizable',[.02,.06,.98,.98],'Retain straight lines and thin structure; lower-damage control.'),
 ('t04',296,'blur','Near door/window framing is softened',[0,.07,.52,.75],'Improve reference-aligned frame detail without degrading parking stripes.'),
]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    source=json.loads((ROOT/'SOURCE_VIEWS.json').read_text())
    lookup={(v['scene'],int(v['view'].split('_')[-1])):v for v in source};records=[];counts={}
    for scene,stem,tag,desc,box,criterion in DATA:
        v=lookup[scene,stem];width,height=Image.open(v['gt']).size
        pixels=[math.floor(box[0]*width),math.floor(box[1]*height),math.ceil(box[2]*width),math.ceil(box[3]*height)]
        assert 0<=pixels[0]<pixels[2]<=width and 0<=pixels[1]<pixels[3]<=height
        count=counts.get((scene,stem),0);counts[scene,stem]=count+1
        records.append(dict(v,region_id=f'{scene}_{stem:06d}_r{count}',symptom_tag=tag,
            observation=desc,roi_normalized_xyxy=box,roi_pixel_xyxy=pixels,
            image_width=width,image_height=height,repair_criterion=criterion,
            label_source='AI visual inspection of historical native seed42 and reference only',
            human_rating=False,mechanism_status='UNDETERMINED',treatment_outputs_inspected=False,
            gt_sha256=sha(v['gt']),baseline_prediction_sha256=sha(v['pred'])))
    result={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status':'BASELINE_ONLY_DISCOVERY_REGION_REGISTER','views_reviewed':len(source),'regions':records,
        'selection':'All5t02+15t04 validation views reviewed. Regions defined using historical baseline/reference only. Registered after current fits launched; secondary discovery analysis, not original preregistration.',
        'limits':['Visual symptoms are not causal/geometry diagnoses.','Floaters denotes shard-like appearance; off-surface location unverified.',
                  'Opacity tag denotes blob/haze appearance; transmittance unverified.','No human/interrater validation.',
                  'No test-view images inspected or rendered.','Keep original full-view/fixed3x3 analyses.',
                  'Report all regions across every arm/seed, including failures and collateral damage.']}
    with (ROOT/'REGIONS.json').open('x') as f:json.dump(result,f,indent=2)
    with (ROOT/'VIEW_FAILURE_REGISTER.tsv').open('x') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['scene','view','region_id','symptom','region','repair_criterion','split','baseline'])
        for x in records:w.writerow([x['scene'],x['view'],x['region_id'],x['symptom_tag'],x['observation'],x['repair_criterion'],x['split'],x['baseline_run']])
    legacy=Path('github/jhapl-nerf/results/failure_taxonomy_sample.tsv')
    rows=list(csv.DictReader(legacy.open(),delimiter='\t'))
    oldplan=Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/PLAN.json')
    plan=json.loads(oldplan.read_text());splits=json.loads((Path(plan['pack'])/'transforms.json').read_text())
    sets={k:{Path(x).stem for x in splits[k+'_filenames']} for k in ('train','val','test')};cross=[]
    for proto,stem in sorted({(x['protocol'],x['image_stem']) for x in rows}):
        tags=sorted({x[k] for x in rows if x['protocol']==proto and x['image_stem']==stem for k in ('primary_tag','secondary_tag') if x[k]})
        cross.append({'documented_capture':'t02','historical_protocol':proto,'view_stem':stem,'historical_tags':tags,
            'current_membership_by_stem':next((k for k,v in sets.items() if stem in v),'missing'),
            'identity_limit':'Raw image identity across protocols not verified; tags not transferred to new runs.'})
    with (ROOT/'HISTORICAL_CROSSWALK.json').open('x') as f:json.dump(cross,f,indent=2)
    print(json.dumps({'views':len(source),'regions':len(records),'historical_cases':len(cross)}))
if __name__=='__main__':main()
