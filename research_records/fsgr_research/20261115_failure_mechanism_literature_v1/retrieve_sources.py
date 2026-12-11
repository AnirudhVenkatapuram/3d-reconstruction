"""Archive primary sources; standard-library only, no research jobs."""
import concurrent.futures
import datetime
import hashlib
import html.parser
import json
from pathlib import Path
import urllib.request

BASE = Path(__file__).resolve().parent
OLD = BASE.parent / '20261106_fsgr_benefit_harm_v1/b0'
SOURCES = {
    'mip': '2311.16493', 'stopthepop': '2402.00525',
    'gaussianshader': '2311.17977', 'deblurring': '2401.00834',
    'robustnerf': '2302.00833', 'robustsplat': '2506.02751',
    'desplat': '2411.19756', 'false_transparency': '2510.15736',
    'vggt': '2503.11651', 'vggtx': '2509.25191',
    'frame_consistent': '2610.23039', 'geometric_understanding': '2512.11508',
    'real_surfaces': '2608.30054', 'quality_survey': '2609.23027',
    'glint': '2603.26181', 'd2gs': '2510.08566',
    'gaussfusion': '2603.25053',
    'self_calibration_full': '2502.09563', 'street': '2401.01339',
    'gofish': '2610.37818', 'attentiongs': '2506.23611',
    'luminance': '2610.00749', 'domegs': '2610.37172',
    'oraclegs': '2509.23258', 'mipnerf360': '2111.12077',
    'refnerf': '2112.03907', 'nerfw': '2008.02268', 'barf': '2104.06405',
}
URLS = {
    'self_calibration': 'https://openaccess.thecvf.com/content/ICCV2025/html/Deng_Self-Calibrating_Gaussian_Splatting_for_Large_Field-of-View_Reconstruction_ICCV_2025_paper.html',
    'glassgs': 'https://aswhalefall.github.io/GlassGS/',
}

class TextParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(); self.lines = []; self.skip = 0
    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'): self.skip += 1
        if tag in ('p', 'div', 'section', 'h1', 'h2', 'h3', 'h4', 'tr'): self.lines.append('\n')
    def handle_endtag(self, tag):
        if tag in ('script', 'style'): self.skip = max(0, self.skip - 1)
    def handle_data(self, data):
        if not self.skip: self.lines.append(data)

def save(key, url, data, extra=None):
    dest = BASE / 'sources' / (key + '.html')
    dest.write_bytes(data)
    parser = TextParser(); parser.feed(data.decode('utf-8', errors='replace'))
    txt = '\n'.join(x.strip() for x in ''.join(parser.lines).splitlines() if x.strip())
    dest.with_suffix('.txt').write_text(txt)
    return dict(key=key, url=url, retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                status='OK', path=str(dest.relative_to(BASE)), sha256=hashlib.sha256(data).hexdigest(),
                bytes=len(data), text_characters=len(txt), **(extra or {}))

def fetch(item):
    key, url = item
    try:
        req = urllib.request.Request(url, headers={'User-Agent':'Research literature audit contact via arXiv source metadata'})
        with urllib.request.urlopen(req, timeout=35) as r:
            data = r.read(); resolved = r.url
        if b'<html' not in data.lower(): raise ValueError('Not HTML')
        return save(key, url, data, {'resolved_url':resolved, 'access':'new_primary_source'})
    except Exception as exc:
        return dict(key=key, url=url, status='ACCESS_GAP', error=str(exc))

def main():
    (BASE / 'sources').mkdir(exist_ok=True)
    records = []
    for rec in json.loads((OLD / 'SOURCE_MANIFEST.json').read_text()):
        if rec['key'] == 'cvpr_review': continue
        src = Path(rec.get('path', ''))
        if src.is_file():
            records.append(save(rec['key'], rec['url'], src.read_bytes(),
                                {'access':'preserved_20261106_archive', 'original_retrieval_utc':rec['retrieved_utc']}))
    items = [(k, 'https://arxiv.org/html/' + v) for k,v in SOURCES.items()] + list(URLS.items())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        records.extend(pool.map(fetch, items))
    (BASE / 'SOURCE_MANIFEST.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps([{k:r[k] for k in ('key','status','bytes','error') if k in r} for r in records], indent=2))

if __name__ == '__main__': main()
