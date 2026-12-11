"""Inventory recorded FSGR evaluations and declared fits; never train or score."""
from pathlib import Path
import collections, csv, datetime, hashlib, json, math, os, re, statistics, subprocess

WORK = Path('/sfs/gpfs/tardis/home/qzf7nj/nerf')
BASE = WORK / 'local_artifacts/fsgr_research'
OUT = Path(__file__).resolve().parent
EXPORT = Path('/scratch/qzf7nj/wriva/wriva_work_exports')
ROOTS = [BASE, WORK/'local_artifacts/fsgr_reruns', WORK/'local_artifacts/fsgr_investigation', EXPORT]
SKIP = {'source','sources','python','__pycache__','.git','images','images_2','images_4','images_8',
        'pairs','val_pairs','test_pairs','panels','renders','features','feature_cache','teacher_cache',
        'depth_cache','fsgr_cache','nerfstudio_models','checkpoints','wandb','tensorboard','vggt',
        'literature_sources','video_encoder_wheels','torch_extensions','audit_development','assets'}
CURRENT = ['20261101_t02_paired_growth_attribution_v1','20261101_t04_paired_growth_attribution_v1',
           '20261101_feature_interactions_replication_v1','20261101_feature_graph_zero_control_v1']
CACHE, SOURCES, ISSUES = {}, {}, []

def read(p):
    p=Path(p).resolve()
    if str(p) not in CACHE:
        try: CACHE[str(p)]=json.loads(p.read_text())
        except (ValueError,OSError): CACHE[str(p)]=None
    return CACHE[str(p)]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def real(p): return str(Path(p).resolve())
def dump(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def stamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def source(p):
    p=Path(p).resolve()
    if not p.is_file(): return None
    key=hashlib.sha256(str(p).encode()).hexdigest()[:20]+p.suffix
    link=OUT/'sources'/key
    if not link.exists(): link.symlink_to(p)
    if str(p) not in SOURCES: SOURCES[str(p)]=dict(sha256=sha(p),href='sources/'+key)
    return 'sources/'+key

def compact(x,depth=0):
    if isinstance(x,dict):
        return {k:compact(v,depth+1) for k,v in x.items() if not any(t in k for t in
            ['source_sha','input_sha','parameter_sha','context_membership','training_stems','camera_order',
             'train_images','validation_images','training_frames','growth_operations','optimizer_before','optimizer_after',
             'gaussian_parameters','per_image','per_view','frames','log','context_indices','statistics','cache_audit'])
            and k not in ['tasks','cases','canary_tasks']}
    if isinstance(x,list): return [compact(v,depth+1) for v in x] if len(x)<=16 else {'items':len(x),'note':'See source file for full list'}
    return x

def discover():
    seen=set();paths=[];counts=collections.Counter()
    for root in ROOTS:
        for base,dirs,files in os.walk(root,followlinks=True):
            if os.path.realpath(base) in seen: dirs[:]=[];continue
            seen.add(os.path.realpath(base))
            dirs[:]=[d for d in dirs if d not in SKIP and 'all_experiments_explorer' not in d
                     and not d.startswith('torch_extensions')]
            for n in files:
                if not n.endswith('.json'): continue
                p=Path(base)/n
                if root==EXPORT and 'fsgr' not in str(p).lower(): continue
                paths.append(p.resolve());counts[str(root)]+=1
    return sorted(set(paths)),counts

def infer_study(p):
    s=str(p)
    if '/fsgr_research/' in s:
        return 'fsgr_research',s.split('/fsgr_research/',1)[1].split('/')[0]
    for root in ROOTS[:3]:
        try: return root.name, str(p.relative_to(root.resolve())).split('/')[0]
        except ValueError: pass
    if str(EXPORT.resolve()) in s:
        pack=str(p.relative_to(EXPORT.resolve())).split('/')[0]
        return 'historical_exports',pack
    return 'external_reference',p.parent.name

def ancestors(directory):
    result=[]
    for p in [directory,*list(directory.parents)[:7]]:
        for name in ['spec.json','PLAN.json','protocol.json','manifest.json']:
            f=p/name
            if f.is_file(): result.append((f,read(f)))
        if p==BASE.resolve() or p==EXPORT.resolve():break
    return [(p,d) for p,d in result if isinstance(d,dict)]

def owner_for_metric(p,d):
    if p.name in ['val.json','test.json'] or p.name.endswith('_metrics.json'): return p.parent
    if p.parent.name in ['validation','final_validation','base_validation','evaluation','test','val','evaluation_validation']:
        return p.parent.parent
    return p.parent

def make_record(p,d):
    directory=owner_for_metric(p,d);origin,study=infer_study(p)
    arm=directory.name;meta=ancestors(directory)
    experiment=d.get('experiment',{})
    auditpaths=[];audits=[]
    for n in ['PAIRED_AUDIT.json','paired_audit.json','component_audit.json','control_audit.json',
              'DROPOUT_AUDIT.json','QUOTA_AUDIT.json','CONSISTENCY_AUDIT.json','training.json',
              'training_complete.json','environment.json','initialization.json','initial_state_audit.json']:
        f=directory/n
        if f.exists():
            a=read(f)
            if isinstance(a,dict): audits.append(a);auditpaths.append(f)
    merged={}
    for _,m in reversed(meta):merged.update(m)
    merged.update(experiment)
    for a in audits:
        for k in ['arm','seed','training_seed','protocol','capture']:
            if k in a:merged[k]=a[k]
    arm=merged.get('arm',arm)
    if p.name.endswith('_metrics.json'):arm=p.name[:-len('_metrics.json')]
    if origin=='historical_exports':
        match=re.search(r'(A[0-4]_[A-Za-z_]+|sweep_(?:sal|dens|beta)_[\d.]+)',p.name)
        if match:arm=match[0]
        elif '/fsgr' in str(p):arm=next((x for x in p.parts if x.startswith('fsgr_') and x!='fsgr_cache'),arm)
    text=str(p)+' '+str(merged.get('pack',''))+' '+str(d.get('checkpoint',''))
    cap=merged.get('capture',merged.get('scene'))
    if cap not in ['t02','t04']:
        m=re.search(r'(?:^|[/_])(t0[24])(?:_|/|$)',text);cap=m[1] if m else 'unknown'
    seed=merged.get('training_seed',merged.get('seed'))
    if seed is None:
        m=re.search(r'(?:seed|/(?:heldout|reconstruction)_s)(\d+)',str(directory));seed=int(m[1]) if m else None
    if isinstance(seed,str) and seed.isdigit():seed=int(seed)
    seed_kind='initial training seed'
    if 'diffuse_replication' in study:
        seed_kind='continuation camera-order seed (shared base)'
        m=re.search(r'seed(\d+)',str(p));seed=int(m[1]) if m else seed
    protocol=merged.get('protocol')
    if protocol not in ['heldout','reconstruction']:
        protocol='heldout' if 'heldout' in text else 'reconstruction' if ('reconstruction' in text or 'train_incl' in text) else 'unknown'
    if study.startswith('20261019_'):protocol='reconstruction'
    if origin=='historical_exports' and protocol=='unknown':protocol='historical split (exposure not verified)'
    poses='WRIVA' if 'wriva_' in study or study in CURRENT or study.startswith('20261029_t02_') or study.startswith('20261028_t02_') or study.startswith('20261028_t04_') or '20261029_t04_' in study else 'unknown'
    if study.startswith('20261019_') or study in ['20261027_evidence_revision_v1','20261027_evidence_revision_v2','20261027_evidence_cycle_v1','20261027_evidence_combination_v1','20261027_density_allocation_v1']:poses='VGGT (legacy pipeline)'
    if 'vggt_validation_reference' in study:poses='VGGT'
    if origin=='fsgr_reruns':poses='VGGT (legacy pipeline)';protocol='reconstruction'
    split=d.get('split','unknown');split='validation' if split=='val' else split
    phase='canary' if 'canary' in str(directory) else 'frozen/replay diagnostic' if p.parent.name=='base_validation' or arm=='audit' or any(x in study for x in ['clearance','lesion','render_geometry_probe','rotation_probe','alignment_probe','backtracking']) else 'evaluation'
    if phase!='frozen/replay diagnostic' and (d.get('adapter_steps') or d.get('continuation_steps') or any(a.get('steps',0)==3000 for a in audits)):phase='continuation/adaptation'
    if origin in ['historical_exports','fsgr_reruns'] and phase=='evaluation':phase='historical evaluation'
    # Avoid interpreting archive labels such as seed43 inside source manifests as the run seed.
    m=re.search(r'(?:seed|/(?:heldout|reconstruction)_s)(\d+)',str(directory))
    if m:seed=int(m[1])
    checkpoint=Path(d['checkpoint']) if isinstance(d.get('checkpoint'),str) else None
    configs=[directory/'requested_config.yml']+([checkpoint.parent.parent/'config.yml'] if checkpoint else [])
    if seed is None:
        for f in configs:
            if f.is_file():
                match=re.search(r'^\s*seed:\s*(\d+)\s*$',f.read_text(),re.M)
                if match:seed=int(match[1]);break
    budget=merged.get('budget',merged.get('budget_percent',100))
    ntrain=None;overlap=None
    for a in audits:
        stems=a.get('training_stems',a.get('train_images',a.get('training_images')))
        if isinstance(stems,list):ntrain=len(stems)
        if 'train_validation_overlap' in a:overlap=a['train_validation_overlap']
        stems=a.get('teacher_cache',{}).get('training_stems') if isinstance(a.get('teacher_cache'),dict) else None
        if ntrain is None and isinstance(stems,list):ntrain=len(stems)
    if ntrain is None and study in CURRENT[:2]:ntrain=85 if cap=='t02' else 255
    if ntrain is None and poses=='WRIVA' and protocol in ['heldout','reconstruction']:
        ntrain=(100 if cap=='t02' else 300) if protocol=='reconstruction' else (85 if cap=='t02' else 255)
        if 'budget' in study:
            m=re.search(r'(?:heldout|reconstruction)_(100|50|25)',str(directory))
            if m:budget=int(m[1]);ntrain={100:85,50:43,25:22}[budget] if protocol=='heldout' else ntrain
    gpu=next((a.get('gpu') for a in audits if isinstance(a.get('gpu'),str)),None)
    settings={}
    for path,m in reversed(meta):
        settings[path.name]=compact({k:v for k,v in m.items() if k not in ['source_sha256','input_sha256','arms','variants','cases','tasks','canary_tasks']})
        for key in ['arms','variants']:
            if isinstance(m.get(key),dict) and arm in m[key]:settings['declared_variant']=compact(m[key][arm])
    if experiment:settings['experiment']=compact({k:v for k,v in experiment.items() if k not in ['source_sha256','input_sha256','variants']})
    for a in audits:
        if isinstance(a.get('settings'),dict):settings['actual_settings']=compact(a['settings'])
        if isinstance(a.get('knobs'),dict):settings['actual_knobs']=compact(a['knobs'])
    final_count=next((a.get('final_gaussians',a.get('final_count')) for a in audits if a.get('final_gaussians',a.get('final_count')) is not None),None)
    seconds=next((a.get('seconds',a.get('training_seconds')) for a in audits if a.get('seconds',a.get('training_seconds')) is not None),None)
    cls=next((a.get('actual_model_class') for a in audits if a.get('actual_model_class')),None)
    native=arm in ['native','native_repeat','native_rgb','stock','stock_continue','full_native_reference','A0_splatfacto','stock_depth_output','vggt_native','native_random','original_native','stronger_native'] or d.get('method_name')=='splatfacto'
    role='native reference' if native else 'control' if arm in ['disabled','disabled_repeat','quota_uniform','drop_zero','drop_zero_repeat','rdr_zero','rdr_zero_repeat','feature_graph_zero','template_adc','uniform_adc'] or arm.endswith('_repeat') else 'active variant'
    if 'full' in str(arm).lower() and not native:role='Full combination'
    row=dict(id=hashlib.sha256(str(p).encode()).hexdigest()[:14],study=study,origin=origin,arm=arm,capture=cap,
        protocol=protocol,pose_source=poses,seed=seed,seed_kind=seed_kind,budget=budget,train_count=ntrain,
        split=split,step=d.get('step'),phase=phase,status='scored' if 'dreamsim' in d['aggregate'] else 'scored (no DreamSim)',
        role=role,metrics=d['aggregate'],per_image=d.get('per_image',[]),views=d.get('num_images',len(d.get('per_image',[]))),
        directory=str(directory),metric_path=str(p),metric_sha256=sha(p),metric_href=source(p),aliases=[],settings=settings,
        sources=[dict(label=f.name,path=str(f),href=source(f)) for f in [*[x for x,_ in meta],*auditpaths] if f.is_file()],
        gpu=gpu,model_class=cls,gaussians=final_count,seconds=seconds,overlap=overlap,auth94=study in CURRENT,
        comparison=None,controls=[],images=[],issues=[])
    for f in configs:
        if f.exists():row['sources'].append(dict(label=f.name,path=str(f),href=source(f)))
    src=d.get('dreamsim_source',{});row['metric_identity']={k:src.get(k) for k in ['dreamsim_version','dreamsim_type']}
    row['weight_digest']=hashlib.sha256(json.dumps(src.get('parameter_sha256',{}),sort_keys=True).encode()).hexdigest() if src.get('parameter_sha256') else None
    return row

def add_metric(p,rows,by_metric):
    p=Path(p).resolve()
    if str(p) in by_metric:return by_metric[str(p)]
    d=read(p)
    if not isinstance(d,dict) or not isinstance(d.get('aggregate'),dict) or not isinstance(d.get('per_image'),list):return None
    if not any(k in d['aggregate'] for k in ['dreamsim','psnr','lpips']):return None
    if p.name=='metrics.json' and (p.parent/'metrics_dreamsim.json').exists():
        r=add_metric(p.parent/'metrics_dreamsim.json',rows,by_metric)
        if r:r['aliases'].append(str(p));by_metric[str(p)]=r
        return r
    r=make_record(p,d);rows.append(r);by_metric[str(p)]=r;return r

def metric_for_dir(directory,split='validation'):
    p=Path(directory)
    options=[p/'validation/metrics_dreamsim.json',p/'final_validation/metrics_dreamsim.json',p/'val.json'] if split=='validation' else [p/'test.json',p/'test/metrics_dreamsim.json']
    return next((f for f in options if f.exists()),None)

def compare(a,b,reason,reused=False):
    if a['id']==b['id'] or a['metrics'].get('dreamsim') is None or b['metrics'].get('dreamsim') is None:return None
    aa={x['image_stem']:x for x in a['per_image']};bb={x['image_stem']:x for x in b['per_image']}
    if not aa or set(aa)!=set(bb):return None
    hashes=all(aa[k].get('ground_truth_sha256') and aa[k]['ground_truth_sha256']==bb[k].get('ground_truth_sha256') for k in aa)
    if any(aa[k].get('ground_truth_sha256') and bb[k].get('ground_truth_sha256') and aa[k]['ground_truth_sha256']!=bb[k]['ground_truth_sha256'] for k in aa):return None
    if a['capture']!=b['capture'] or a['protocol']!=b['protocol'] or a['split']!=b['split']:return None
    if a['seed'] is not None and b['seed'] is not None and a['seed']!=b['seed']:return None
    identity=a['weight_digest'] and a['weight_digest']==b['weight_digest']
    deltas=[dict(stem=k,candidate=aa[k].get('dreamsim'),native=bb[k].get('dreamsim'),delta=aa[k]['dreamsim']-bb[k]['dreamsim']) for k in aa if 'dreamsim' in aa[k] and 'dreamsim' in bb[k]]
    strict=bool(hashes and identity and a['step']==b['step'] and a['pose_source']==b['pose_source']
        and a['gpu'] and a['gpu']==b['gpu'] and a['train_count']==b['train_count']
        and a['phase']==b['phase'] and a['budget']==b['budget'])
    return dict(native_id=b['id'],native_arm=b['arm'],native_dreamsim=b['metrics']['dreamsim'],native_metrics=b['metrics'],
        delta=a['metrics']['dreamsim']-b['metrics']['dreamsim'],win=a['metrics']['dreamsim']<b['metrics']['dreamsim'],
        views_won=sum(x['delta']<0 for x in deltas),views_total=len(deltas),per_view=deltas,reason=reason,
        reused=reused,gt_hashes_match=bool(hashes),weights_match=bool(identity),strict_metadata_match=strict,
        shared_state=a['auth94'] and b['auth94'] and a['study']==b['study'] and 'paired_growth' in a['study'],
        native_path=b['directory'])

def task_directory(stage,plan,t):
    if 'paired_growth_attribution' in stage.name or 'paired_shift' in stage.name:
        return stage/'full'/f'seed{t["seed"]}'/t['arm']
    case=t.get('case')
    if isinstance(case,str):
        if case.startswith('/'):return Path(case)/t['arm']
        resolved=plan.get('cases',{}).get(case)
        if isinstance(resolved,str):return Path(resolved)/t['arm']
        if (stage/'cases'/case).exists():return stage/'cases'/case/t['arm']
    if 'seed' in t and (stage/'cases'/f'seed{t["seed"]}').exists():return stage/'cases'/f'seed{t["seed"]}'/t['arm']
    if t.get('protocol') and (stage/'cases'/t['protocol']).exists():return stage/'cases'/t['protocol']/t['arm']
    if isinstance(t.get('output'),str):return Path(t['output'])
    return None

def main():
    for name in ['sources','assets']: (OUT/name).mkdir(exist_ok=True)
    paths,scan_counts=discover();rows=[];by_metric={};meta=[];parse_errors=[]
    for p in paths:
        d=read(p)
        if d is None:parse_errors.append(str(p));continue
        add_metric(p,rows,by_metric)
        if p.name in ['PLAN.json','spec.json','protocol.json','manifest.json']:meta.append((p,d))
    # Historical same-pack native evaluations are context, never silently promoted to matched modern controls.
    legacy_dirs={Path(r['metric_path']).parent for r in rows if r['origin']=='historical_exports'}
    for directory in legacy_dirs:
        for p in directory.glob('*splatfacto*.json'):add_metric(p,rows,by_metric)
    # Import the declared native links from the prior audited comparison inventory.
    declared={}
    inv=read(BASE/'20261030_native_win_inventory_v1/COMPARISONS.json')
    for x in inv['rows']:
        a=metric_for_dir(x['candidate']);b=metric_for_dir(x['native'])
        if a and b:
            ra=add_metric(a,rows,by_metric);rb=add_metric(b,rows,by_metric)
            if ra and rb:declared[ra['id']]=(rb,'previous audited fixed native reference',x['reused_native_reference'])
    # Every declared full task is retained, even if no score exists yet.
    bindings=[];unresolved=[]
    for p,plan in meta:
        if p.name!='PLAN.json' or not isinstance(plan,dict):continue
        stage=p.parent
        for index,t in enumerate(plan.get('tasks',[])):
            if not isinstance(t,dict) or 'arm' not in t:continue
            directory=task_directory(stage,plan,t)
            if directory is None:
                unresolved.append(dict(plan=str(p),task=t));continue
            directory=directory.resolve();m=metric_for_dir(directory)
            row=add_metric(m,rows,by_metric) if m else next((r for r in rows if r['directory']==str(directory)),None)
            if row is None:
                study=infer_study(p)[1]
                row=dict(id=hashlib.sha256(str(directory).encode()).hexdigest()[:14],study=study,origin='declared task',arm=t['arm'],
                    capture=plan.get('capture','t02' if 't04' not in study else 't04'),protocol=t.get('protocol','heldout' if 'paired' in study else 'unknown'),
                    pose_source='WRIVA' if 'wriva' in study or study in CURRENT else 'unknown',seed=t.get('seed',42),seed_kind='initial training seed',
                    budget=t.get('budget',100),train_count=None,split='validation',step=None,phase='declared fit',status='no final score',role='active variant',
                    metrics={},per_image=[],views=0,directory=str(directory),metric_path=None,metric_href=None,aliases=[],settings=dict(task=t),
                    sources=[dict(label='PLAN.json',path=str(p),href=source(p))],gpu=None,gaussians=None,seconds=None,overlap=None,
                    auth94=study in CURRENT,comparison=None,controls=[],images=[],issues=[])
                rows.append(row)
                if study in ['20261028_t02_quota_attention_v1','20261029_t02_paired_shift_v1',
                             '20261029_t04_dropout_locked_transport_v1','20261028_wriva_recreation_budget_pilot_v1']:
                    row.update(status='archived plan (no final score)',phase='archived plan')
            if row['study'] in CURRENT:
                row['capture']=plan.get('capture','t02');row['protocol']=t.get('protocol','heldout');row['seed']=t['seed'];row['auth94']=True
            bindings.append((stage,plan,index,t,row))
    # Include completed canaries, prefixes, partial attempts and explicit failures without inventing a score.
    represented={r['directory'] for r in rows}
    audit_names={'component_audit.json','PAIRED_AUDIT.json','paired_audit.json','training_complete.json',
                 'training.json','RESOURCE_FAILURE.json','FAILURE.json'}
    for p in paths:
        if p.name not in audit_names or str(p.parent) in represented:continue
        a=read(p)
        if not isinstance(a,dict):continue
        fake=dict(aggregate={},per_image=[],split='validation',step=a.get('final_step',a.get('iterations',0)-1))
        r=make_record(p,fake)
        r.update(metric_path=None,metric_href=None,status='training record (no evaluation)',phase='training/probe without scores')
        if a.get('canary') or 'canary' in str(p.parent):r.update(status='canary training complete' if a.get('status')=='passed' or p.name=='training_complete.json' else 'canary record',phase='canary')
        if p.name in ['RESOURCE_FAILURE.json','FAILURE.json']:
            r.update(status=a.get('status','failed'),phase='failed attempt');r['settings']['failure']=compact(a)
        r['sources'].append(dict(label=p.name,path=str(p),href=source(p)))
        rows.append(r);represented.add(str(p.parent))
    failures=read(BASE/'20261028_wriva_original_components_v2/original_feature_full_release_20261028_v1/ALL_ORIGINAL_COMPONENT_RESULTS.json')
    if failures:
        for x in failures['rows']:
            if x.get('status')!='resource_failure':continue
            r=next((r for r in rows if r['directory']==real(x['directory']) and not r['metrics']),None)
            if r:
                r.update(status='resource_failure',phase='failed attempt',seed=x['training_seed'],capture=x['capture'],protocol=x['task']['protocol'])
                r['settings'].update(actual_settings=x['settings'],failure_reasons={k:v.get('error') for k,v in x['failures'].items()})
    # Controls from the same case, exact paired task, or explicit prior inventory.
    for r in rows:
        if r['role']=='native reference' or not r['metrics']:continue
        if r['id'] in declared:
            b,reason,reused=declared[r['id']];r['comparison']=compare(r,b,reason,reused)
        local=[b for b in rows if b['role']=='native reference' and b['id']!=r['id']
            and Path(b['directory']).parent==Path(r['directory']).parent and b['split']==r['split']]
        local.sort(key=lambda b:(b['step']!=r['step'],b['phase']!=r['phase'],{'native':0,'native_rgb':1,'stock':2,'stock_depth_output':3,'full_native_reference':4,'native_repeat':5}.get(b['arm'],6),b['metric_path'] or ''))
        if not r['comparison']:
            for b in local:
                c=compare(r,b,'native control in the same case')
                if c:r['comparison']=c;break
        if not r['comparison']:
            # Follow explicit native-reference pointers rather than choosing the lowest observed score.
            refs=[]
            for _,spec in ancestors(Path(r['directory'])):
                for key in ['reference_native_rgb','reference_depth_output','reference_native_depth_output','reference_validation']:
                    if isinstance(spec.get(key),str):refs.append((Path(spec[key]),key))
                if isinstance(spec.get('reference_native_run'),str):
                    refs.append((Path(spec['reference_native_run'])/'stock_depth_output','reference_native_run'))
                stock=spec.get('reference_arms',{}).get('stock') if isinstance(spec.get('reference_arms'),dict) else None
                if isinstance(stock,str):refs.append((Path(stock),'reference_arms.stock'))
            for path,key in refs:
                metric=path if path.is_file() else metric_for_dir(path,r['split'])
                b=add_metric(metric,rows,by_metric) if metric else None
                if b and b['role']=='native reference':
                    c=compare(r,b,'explicit spec pointer: '+key,True)
                    if c:r['comparison']=c;break
        for b in rows:
            if b['arm'] not in ['native','native_repeat','disabled','disabled_repeat','quota_uniform'] or b['id']==r['id']:continue
            if Path(b['directory']).parent==Path(r['directory']).parent and r['split']==b['split']:
                c=compare(r,b,'same-case repeated/control comparison')
                if c:r['controls'].append(c)
        if not r['comparison'] and r['study'] in CURRENT[2:]:
            # Seed42 pair and graph-zero cases use the declared original feature discovery baseline.
            bdir=BASE/'20261029_t02_feature_budget_completion_v1/cases'/f'{r["protocol"]}_100/native'
            bm=metric_for_dir(bdir)
            if bm and r['seed']==42:
                b=by_metric.get(real(bm)) or add_metric(bm,rows,by_metric)
                r['comparison']=compare(r,b,'reused seed42 feature-discovery native',True)
    # Capture scheduled state for the 94 full fits, including pending/failed jobs.
    ids=[];executions={}
    for name in CURRENT:
        e=read(BASE/name/'execution.json');executions[name]=e
        ids += [e['jobs'][k]['job_id'] for k in ['full','collect']]
    ids.append('22260827')
    raw=subprocess.run(['sacct','-X','-j',','.join(ids),'-n','-P','-o','JobID,State,ExitCode,Elapsed,Account'],text=True,capture_output=True,check=True).stdout
    (OUT/'sacct.txt').write_text(raw);states={}
    for line in raw.splitlines():
        f=line.split('|')
        if len(f)<5:continue
        job,state,exitcode,elapsed,account=f[:5];item=dict(state=state,exitcode=exitcode,elapsed=elapsed,account=account)
        m=re.fullmatch(r'(\d+)_\[([^]]+)\]',job)
        if m:
            for part in m[2].split('%')[0].split(','):
                a,_,b=part.partition('-')
                for index in range(int(a),int(b or a)+1):states[m[1]+'_'+str(index)]=item
        else:states[job]=item
    campaign=[]
    for stage,plan,index,t,r in bindings:
        if stage.name not in CURRENT:continue
        job=executions[stage.name]['jobs']['full']['job_id']+'_'+str(index)
        r['job_id']=job;r['scheduler']=states.get(job,dict(state='UNKNOWN'))
        if not r['metrics']:r['status']=r['scheduler']['state'].lower()
        campaign.append(r['id'])
    assert len(campaign)==94 and len(set(campaign))==94,(len(campaign),len(set(campaign)))
    # Associate actual rendered PNGs. Existing metric hashes are checked once per physical file.
    image_checks={};image_errors=[]
    for r in rows:
        if not r['metrics']:continue
        mp=Path(r['metric_path']);directory=Path(r['directory'])
        for im in r['per_image']:
            stem=im['image_stem'];entry=dict(stem=stem,dreamsim=im.get('dreamsim'))
            for prefix,key in [('pred','prediction_sha256'),('gt','ground_truth_sha256')]:
                candidates=[mp.parent/'pairs'/f'{prefix}_{stem}.png',mp.parent/(r['split'][:3]+'_pairs')/f'{prefix}_{stem}.png',
                    directory/('val_pairs' if r['split']=='validation' else 'test_pairs')/f'{prefix}_{stem}.png']
                path=next((p for p in candidates if p.exists()),None)
                if path:
                    digest=im.get(key)
                    if digest:
                        if real(path) not in image_checks:image_checks[real(path)]=sha(path)
                        if image_checks[real(path)]!=digest:image_errors.append(dict(path=str(path),expected=digest))
                    linkname=hashlib.sha256(real(path).encode()).hexdigest()[:24]+'.png';link=OUT/'assets'/linkname
                    if not link.exists():link.symlink_to(path.resolve())
                    entry[prefix]='assets/'+linkname
            r['images'].append(entry)
    assert not image_errors,image_errors[:3]
    # Summaries never combine different campaigns/protocols/budgets or calibration sources.
    groups=collections.defaultdict(list)
    for r in rows:
        if r['comparison'] and r['role']!='native reference':
            signature=json.dumps(r['settings'].get('actual_settings',r['settings'].get('declared_variant',{})),sort_keys=True)
            groups[(r['study'],r['capture'],r['protocol'],str(r['budget']),r['split'],r['arm'],r['phase'],r['step'],signature)].append(r)
    summary=[]
    for key,rr in groups.items():
        # Distinct evaluation records are retained in the ledger; one per initial seed enters seed summaries.
        byseed=collections.defaultdict(list)
        for r in rr:byseed[r['seed']].append(r)
        if any(len(v)>1 for v in byseed.values()):
            ISSUES.append(dict(group=list(key[:6]),reason='multiple evaluations per seed; no consistency summary',rows=[r['id'] for r in rr]));continue
        seed_rows=sorted(rr,key=lambda r:str(r['seed']));n=len(seed_rows)
        s=dict(id=hashlib.sha256(str(key).encode()).hexdigest()[:14],study=key[0],capture=key[1],protocol=key[2],budget=key[3],split=key[4],arm=key[5],phase=key[6],step=key[7],role=rr[0]['role'],
            seeds=[r['seed'] for r in seed_rows],n=n,wins=sum(r['comparison']['win'] for r in seed_rows),
            mean=statistics.mean(r['metrics']['dreamsim'] for r in rr),native_mean=statistics.mean(r['comparison']['native_dreamsim'] for r in rr),
            delta=statistics.mean(r['comparison']['delta'] for r in rr),views_won=sum(r['comparison']['views_won'] for r in rr),views_total=sum(r['comparison']['views_total'] for r in rr),
            strict=all(r['comparison']['strict_metadata_match'] for r in rr),reused=any(r['comparison']['reused'] for r in rr),
            all_seed_wins=n>=3 and all(r['comparison']['win'] for r in rr) and all(r['seed_kind']=='initial training seed' for r in rr),
            both_native_available=sum(len([c for c in r['controls'] if c['native_arm'] in ['native','native_repeat']])==2 for r in rr),
            four_controls_available=sum(len([c for c in r['controls'] if c['native_arm'] in ['native','native_repeat','disabled','disabled_repeat']])==4 for r in rr),
            wins_both_native=sum(all(c['win'] for c in r['controls'] if c['native_arm'] in ['native','native_repeat']) and
                                 len([c for c in r['controls'] if c['native_arm'] in ['native','native_repeat']])==2 for r in rr),
            wins_all_four=sum(all(c['win'] for c in r['controls'] if c['native_arm'] in ['native','native_repeat','disabled','disabled_repeat']) and
                                 len([c for c in r['controls'] if c['native_arm'] in ['native','native_repeat','disabled','disabled_repeat']])==4 for r in rr),
            auth94=any(r['auth94'] for r in rr),rows=[r['id'] for r in seed_rows])
        summary.append(s)
    completed94=sum(bool(next(r for r in rows if r['id']==i)['metrics'].get('dreamsim') is not None) for i in campaign)
    for id in campaign:
        r=next(r for r in rows if r['id']==id)
        if not r['metrics']:continue
        directory=Path(r['directory']);audit=read(directory/('PAIRED_AUDIT.json' if 'paired_growth' in r['study'] else 'component_audit.json'))
        assert audit['status']=='passed' and audit.get('final_step',audit.get('iterations',0)-1)==29999
        assert audit['gpu']=='NVIDIA RTX A6000' and r['step']==29999 and r['split']=='validation'
        assert r['scheduler']['account']=='ml_at_uva'
        assert read(r['metric_path'])['reporting_test_scored'] is False
        if 'feature_graph_zero' in r['study']:
            assert audit['statistics']['zero_feature_gradient_steps']==30000
            assert audit['statistics']['actual_feature_rgb_gradient_norm_after_zero']==0
    result=dict(created_utc=stamp(),rows=rows,summary=summary,campaign_ids=campaign,
        campaign_completed=completed94,campaign_expected=94,campaign_states=dict(collections.Counter(next(r for r in rows if r['id']==i)['scheduler']['state'] for i in campaign)),
        collectors={k:v for k,v in states.items() if '_' not in k},scope=dict(roots=[str(p) for p in ROOTS],metadata_files=len(paths),scan_counts=dict(scan_counts),
        raw_metric_records=len(by_metric),evaluation_records=sum(bool(r['metrics']) for r in rows),declared_without_scores=sum(not r['metrics'] for r in rows),
        canary_records=sum(r['phase']=='canary' for r in rows),failed_attempts=sum(r['phase']=='failed attempt' for r in rows),
        unmatched_scored=sum(bool(r['metrics']) and r['role']!='native reference' and not r['comparison'] for r in rows),parse_errors=parse_errors,
        unresolved_plan_tasks=unresolved,image_hashes_checked=len(image_checks),image_hash_failures=image_errors,summary_issues=ISSUES),
        limitations=['Historical test evaluations are displayed from existing artifacts only; no new tests scored.',
            'Canary/probe/continuation/legacy evaluations are distinct from full independent training runs.',
            'No matches are invented where native reference, GT identities or seed provenance are uncertain.',
            'Three seeds at one campus are not independent-site confirmation. Reused native references are labeled.',
            'Lower DreamSim is a descriptive win, not significance, improved geometry or an identified mechanism.'])
    dump(OUT/'DATA.json',result);dump(OUT/'SOURCES.json',SOURCES)
    dump(OUT/'COVERAGE.json',dict(**result['scope'],limitations=result['limitations'],all_scanned_json=[str(p) for p in paths]))
    fields=['id','study','arm','capture','protocol','pose_source','seed','seed_kind','budget','train_count','split','step','phase','role','status','gpu','gaussians','seconds','job_id','metric_path','directory']
    with (OUT/'all_runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fields+['dreamsim','psnr','ssim','lpips','native_dreamsim','delta','native_comparison_reason']);w.writeheader()
        for r in rows:
            c=r['comparison'] or {};w.writerow({**{k:r.get(k) for k in fields},**{k:r['metrics'].get(k) for k in ['dreamsim','psnr','ssim','lpips']},
                'native_dreamsim':c.get('native_dreamsim'),'delta':c.get('delta'),'native_comparison_reason':c.get('reason')})
    template=(OUT/'template.html').read_text();payload=json.dumps(result,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    (OUT/'index.html').write_text(template.replace('__DATA__',payload))
    lines=['# All recorded FSGR experiments: inventory', '',f'Snapshot UTC: {result["created_utc"]}',
        f'Evaluation records: {result["scope"]["evaluation_records"]}; declared rows without final scores: {result["scope"]["declared_without_scores"]}.',
        f'AUTH-94 scored endpoints: {completed94}/94; scheduler: {result["campaign_states"]}.',
        f'Existing scored PNG hashes checked: {len(image_checks)}; mismatches: {len(image_errors)}.','',
        '## Three-seed mean wins against the identified native reference','',
        '| Study | Protocol | Variant | Native | Variant | Seeds won | View pairs won | Strict metadata |',
        '|---|---|---|---:|---:|---:|---:|---|']
    for s in sorted(summary,key=lambda s:s['delta']):
        if s['all_seed_wins']:lines.append(f'| {s["study"]} | {s["capture"]}/{s["protocol"]} | {s["arm"]} | {s["native_mean"]:.6f} | {s["mean"]:.6f} | {s["wins"]}/{s["n"]} | {s["views_won"]}/{s["views_total"]} | {s["strict"]} |')
    lines += ['',*result['limitations'],'','Full source links/settings, all negative rows, per-image scores and unpaired records are in index.html, DATA.json, all_runs.csv and COVERAGE.json.']
    (OUT/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:result[k] for k in ['created_utc','campaign_completed','campaign_states']},indent=2))
    print('coverage',json.dumps({k:v for k,v in result['scope'].items() if k not in ['unresolved_plan_tasks','parse_errors','summary_issues']},indent=2))
    print('consistent groups',[(s['study'],s['arm'],s['wins'],s['n'],s['delta']) for s in summary if s['all_seed_wins']])

if __name__=='__main__':main()
