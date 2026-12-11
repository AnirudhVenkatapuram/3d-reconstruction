"""Copy browser-referenced resources into a portable, deduplicated download."""
from pathlib import Path
import collections,datetime,hashlib,json,os,re,shutil,zipfile

SOURCE=Path(__file__).resolve().parent
PARENT=Path('/scratch/qzf7nj/wriva/report_downloads')
DEST=PARENT/'fsgr_experiment_explorer_20261102'
ZIP=PARENT/(DEST.name+'.zip')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def rewrite(obj,mapping):
    if isinstance(obj,str):return mapping.get(obj,obj)
    if isinstance(obj,list):return [rewrite(x,mapping) for x in obj]
    if isinstance(obj,dict):return {k:rewrite(v,mapping) for k,v in obj.items()}
    return obj

def main():
    if DEST.exists() or ZIP.exists():raise RuntimeError('Preserve existing download package')
    DEST.mkdir();(DEST/'assets').mkdir();(DEST/'sources').mkdir()
    data=json.loads((SOURCE/'DATA.json').read_text());mapping={};digest_by_link={};copied=collections.Counter();bytes_before=0
    links=set()
    for r in data['rows']:
        if r.get('metric_href'):links.add(r['metric_href'])
        for s in r['sources']:
            if s.get('href'):links.add(s['href'])
        for im in r['images']:
            for k in ['pred','gt']:
                if im.get(k):links.add(im[k])
    for index,link in enumerate(sorted(links)):
        original=SOURCE/link
        if not original.is_file():raise RuntimeError('Missing resource: '+str(original))
        digest=sha(original);extension=original.suffix;kind=link.split('/')[0]
        assert kind in ['assets','sources']
        target=kind+'/'+digest+extension;mapping[link]=target;digest_by_link[target]=digest
        bytes_before+=original.stat().st_size
        if not (DEST/target).exists():
            shutil.copyfile(original,DEST/target)
            assert not (DEST/target).is_symlink()
            copied[kind]+=1
        if index%1000==0:print(json.dumps(dict(resources_processed=index,unique_files=sum(copied.values()))),flush=True)
    portable=rewrite(data,mapping)
    (DEST/'DATA.json').write_text(json.dumps(portable,indent=2,allow_nan=False)+'\n')
    text=(SOURCE/'index.html').read_text();start='<script id="data" type="application/json">'
    left,sep,right=text.partition(start);assert sep
    _,sep,tail=right.partition('</script>');assert sep
    payload=json.dumps(portable,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    html=left+start+payload+'</script>'+tail
    html=html.replace('Image and raw-source links require the shared workspace paths to remain available.',
                      'This download includes the images and linked source files. Keep this folder together; no shared workspace access is needed to view it.')
    (DEST/'index.html').write_text(html)
    for name in ['all_runs.csv','COVERAGE.json','sacct.txt','FINDINGS.md']:
        shutil.copyfile(SOURCE/name,DEST/name)
    sources=rewrite(json.loads((SOURCE/'SOURCES.json').read_text()),mapping)
    (DEST/'SOURCES.json').write_text(json.dumps(sources,indent=2)+'\n')
    (DEST/'OPEN_ME.txt').write_text('Open index.html in your browser. Keep this entire folder together.\nImages are full-resolution originals, deduplicated by exact file content.\nAll image and source links are local. Original HPC paths remain as provenance text only.\nThis is the existing report snapshot, not a new experiment or scoring run.\n')
    # Validate both nested data references and static document links, with no symlinks or escapes.
    references=set()
    def collect(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if k in ['href','metric_href','pred','gt'] and isinstance(v,str) and v.startswith(('assets/','sources/')):references.add(v)
                collect(v)
        elif isinstance(obj,list):
            for v in obj:collect(v)
    collect(portable);collect(sources)
    for value in re.findall(r'(?:href|src)="([^"\n]+)"',html):
        if '${' in value or value.startswith(('http:','https:','data:','#')):continue
        references.add(value)
    for ref in references:
        path=(DEST/ref).resolve()
        assert path.is_relative_to(DEST.resolve()) and path.is_file(),ref
    allfiles=sorted(p for p in DEST.rglob('*') if p.is_file())
    assert all(not p.is_symlink() for p in DEST.rglob('*'))
    # Verify copied binary and raw-source bytes before building the archive.
    for target,digest in digest_by_link.items():assert sha(DEST/target)==digest,target
    root_hashes={p.name:sha(p) for p in allfiles if p.parent==DEST}
    copied_bytes=sum(p.stat().st_size for p in allfiles)
    report=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source=str(SOURCE),
        folder=str(DEST),zip=str(ZIP),original_resource_references=len(links),unique_assets=copied['assets'],
        unique_sources=copied['sources'],original_referenced_bytes=bytes_before,folder_bytes=copied_bytes,
        local_browser_references_checked=len(references),symlinks=0,full_resolution=True,
        source_scores_unchanged=all(a['metrics']==b['metrics'] for a,b in zip(data['rows'],portable['rows'])),
        root_sha256=root_hashes,resource_sha256=digest_by_link)
    assert report['source_scores_unchanged']
    (DEST/'PACKAGE_MANIFEST.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['resource_sha256','root_sha256']},indent=2),flush=True)
    # PNG files are already compressed; store them to avoid a slow, unhelpful recompression.
    with zipfile.ZipFile(ZIP,'w',allowZip64=True) as z:
        for path in sorted(p for p in DEST.rglob('*') if p.is_file()):
            kind=zipfile.ZIP_STORED if path.suffix=='.png' else zipfile.ZIP_DEFLATED
            z.write(path,arcname=str(Path(DEST.name)/path.relative_to(DEST)),compress_type=kind,compresslevel=6)
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        assert len(z.infolist())==len([p for p in DEST.rglob('*') if p.is_file()])
    report.update(zip_bytes=ZIP.stat().st_size,zip_sha256=sha(ZIP),zip_crc_verified=True)
    (SOURCE/'PORTABLE_PACKAGE.json').write_text(json.dumps({k:v for k,v in report.items() if k!='resource_sha256'},indent=2)+'\n')
    alias=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/downloads')
    if not alias.exists():alias.symlink_to(PARENT,target_is_directory=True)
    print(json.dumps(dict(status='complete',folder=str(DEST),archive=str(ZIP),archive_bytes=ZIP.stat().st_size),indent=2),flush=True)

if __name__=='__main__':main()
