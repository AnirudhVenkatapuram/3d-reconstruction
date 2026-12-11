#!/usr/bin/env python3
"""Exercise the generated offline page in an already-running Chromium CDP session."""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path
import websocket


def verify(folder, port):
    pages = json.load(urllib.request.urlopen(f'http://localhost:{port}/json'))
    page = next(p for p in pages if p['type'] == 'page')
    ws = websocket.create_connection(page['webSocketDebuggerUrl'], origin=f'http://localhost:{port}', timeout=30)
    number, errors = 0, []

    def call(method, params=None):
        nonlocal number
        number += 1
        request_id = number
        ws.send(json.dumps({'id': request_id, 'method': method, 'params': params or {}}))
        while True:
            msg = json.loads(ws.recv())
            if msg.get('method') == 'Runtime.exceptionThrown':
                errors.append(msg['params'])
            if msg.get('id') == request_id:
                if 'error' in msg:
                    raise RuntimeError(msg['error'])
                return msg.get('result', {})

    def evaluate(expression):
        r = call('Runtime.evaluate', {'expression': expression, 'returnByValue': True, 'awaitPromise': True})
        if 'exceptionDetails' in r:
            raise RuntimeError(r['exceptionDetails'])
        return r.get('result', {}).get('value')

    call('Page.enable'); call('Runtime.enable')
    call('Emulation.setDeviceMetricsOverride', {'width': 1440, 'height': 1100, 'deviceScaleFactor': 1, 'mobile': False})
    url = (folder / 'index.html').as_uri() + '?qa=' + str(time.time_ns())
    call('Page.navigate', {'url': url})
    ready_expression = 'window.PAPER2_READY === true && location.href === ' + json.dumps(url)
    for _ in range(100):
        if evaluate(ready_expression):
            break
        time.sleep(.1)
    assert evaluate(ready_expression), errors
    # Load all images currently represented in the page, including below the fold.
    evaluate("document.querySelectorAll('img').forEach(i=>i.loading='eager')")
    evaluate("Promise.all([...document.images].map(i=>i.decode().catch(()=>null)))")
    initial = evaluate("({width:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth,images:[...document.images].length,broken:[...document.images].filter(i=>i.complete&&!i.naturalWidth).map(i=>i.src),charts:document.querySelectorAll('.chart svg, .exposure-chart svg').length})")
    assert not initial['overflow'], initial
    assert not initial['broken'], initial
    assert initial['charts'] == 8, initial

    def screenshot(name, target=None):
        evaluate("document.documentElement.style.scrollBehavior='auto'")
        if target:
            evaluate(f"document.getElementById({json.dumps(target)}).scrollIntoView({{block:'start',behavior:'instant'}})")
        else:
            evaluate('window.scrollTo(0,0)')
        time.sleep(.2)
        b64 = call('Page.captureScreenshot', {'format': 'png', 'captureBeyondViewport': False})['data']
        path = folder / 'qa' / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(base64.b64decode(b64))

    screenshot('desktop_intro.png')
    screenshot('desktop_baseline.png', 'baseline')
    screenshot('desktop_comparison.png', 'nativeCompare')
    screenshot('desktop_budget.png', 'budget')
    checks = evaluate("""(()=>{
      const checks=[];
      for(const id of ['protocolSwitch','baselineProtocol','componentProtocol','budgetProtocol']){
        const root=document.getElementById(id);
        for(const b of root.querySelectorAll('button')){
          b.click();checks.push({id,value:b.dataset.value,pressed:b.getAttribute('aria-pressed')==='true'});
        }
        root.querySelector('button').click();
      }
      for(const value of ['density','feature','weight']){
        document.querySelector('[data-method="'+value+'"]').click();
        checks.push({id:'method',value,ok:document.getElementById('guideDemo').innerHTML.length>300});
      }
      for(const id of ['baselineImageProtocol','baselineImageSeed','baselineImageView','componentView','budgetMetric','budgetView','pairedProtocol','pairedSeed']){
        const el=document.getElementById(id),original=el.value;
        for(const option of el.options){el.value=option.value;el.dispatchEvent(new Event('change'));checks.push({id,value:el.value,ok:true});}
        el.value=original;el.dispatchEvent(new Event('change'));
      }
      const slider=document.getElementById('nativeCompare-slider');slider.value='20';slider.dispatchEvent(new Event('input'));
      checks.push({id:'comparison-slider',ok:document.querySelector('#nativeCompare .ref-layer').style.clipPath==='inset(0px 80% 0px 0px)'||document.querySelector('#nativeCompare .ref-layer').style.clipPath==='inset(0 80% 0 0)'});
      slider.value='50';slider.dispatchEvent(new Event('input'));
      const toy=document.getElementById('detail'),before=document.querySelectorAll('#detailDemo ellipse').length;
      toy.value='100';toy.dispatchEvent(new Event('input'));checks.push({id:'detail-slider',ok:document.querySelectorAll('#detailDemo ellipse').length>before});
      toy.value='45';toy.dispatchEvent(new Event('input'));
      return checks;
    })()""")
    assert all(c.get('ok', c.get('pressed', False)) for c in checks), checks
    evaluate("Promise.all([...document.images].map(i=>i.decode().catch(()=>null)))")
    call('Emulation.setDeviceMetricsOverride', {'width': 390, 'height': 844, 'deviceScaleFactor': 1, 'mobile': True})
    mobile = evaluate("({width:innerWidth,bodyWidth:document.documentElement.scrollWidth,overflow:document.documentElement.scrollWidth>innerWidth,broken:[...document.images].filter(i=>i.complete&&!i.naturalWidth).map(i=>i.src)})")
    assert not mobile['overflow'], mobile
    assert not mobile['broken'], mobile
    screenshot('mobile_intro.png')
    screenshot('mobile_comparison.png', 'nativeCompare')
    assert not errors, errors
    report = {'status': 'passed', 'desktop': initial, 'mobile': mobile, 'interactive_checks': checks,
              'javascript_exceptions': errors, 'scope': 'Offline file:// page; JS execution, UI controls, charts, loaded images and desktop/mobile overflow.'}
    (folder / 'qa/browser_checks.json').write_text(json.dumps(report, indent=2) + '\n')
    ws.close()
    print(json.dumps({'status': 'passed', 'interactive_checks': len(checks), 'desktop': initial, 'mobile': mobile}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path)
    ap.add_argument('--port', type=int, default=9229)
    args = ap.parse_args()
    verify(args.folder.resolve(), args.port)
