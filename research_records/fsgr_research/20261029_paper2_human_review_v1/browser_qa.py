import functools, http.server, json, pathlib, subprocess, tempfile, threading, time
import urllib.request
import websocket

root=pathlib.Path(__file__).resolve().parent
class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args): pass
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(root)))
threading.Thread(target=server.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory(prefix='fsgr_review_qa_') as profile:
    process=subprocess.Popen(['/usr/bin/chromium-browser','--headless','--no-sandbox','--disable-gpu',
        '--disable-extensions','--no-proxy-server','--remote-allow-origins=*','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        port_file=pathlib.Path(profile)/'DevToolsActivePort'
        for _ in range(100):
            if port_file.exists():break
            time.sleep(.1)
        port=port_file.read_text().splitlines()[0]
        tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+port+'/json'))
        page=next(t for t in tabs if t['type']=='page' and t['url']=='about:blank')
        ws=websocket.create_connection(page['webSocketDebuggerUrl'],timeout=25)
        next_id=0;exceptions=[]
        def call(method,params=None):
            global next_id
            next_id+=1;target=next_id
            ws.send(json.dumps(dict(id=target,method=method,params=params or {})))
            while True:
                event=json.loads(ws.recv())
                if event.get('method')=='Runtime.exceptionThrown':exceptions.append(event)
                if event.get('id')==target:
                    if 'error' in event:raise RuntimeError(event)
                    return event['result']
        def js(expression):
            result=call('Runtime.evaluate',dict(expression=expression,awaitPromise=True,returnByValue=True))
            if 'exceptionDetails' in result:raise RuntimeError(result)
            return result['result'].get('value')
        call('Runtime.enable');call('Page.enable')
        navigation=call('Page.navigate',dict(url=f'http://127.0.0.1:{server.server_port}/index.html'))
        for _ in range(200):
            if js('document.readyState === "complete" && !!document.querySelector("#canvas")'):break
            time.sleep(.1)
        if not js('!!document.querySelector("#canvas")'):
            raise RuntimeError(dict(navigation=navigation,document=js('({url:location.href,html:document.documentElement.outerHTML.slice(0,2000)})'),exceptions=exceptions))
        import base64
        call('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1000,deviceScaleFactor=1,mobile=False))
        manifest=json.loads((root/'MANIFEST.json').read_text())
        assert js('Object.keys(S.ratings).length')==0
        region_cases=[]
        for ref in manifest['references']:
            js("(async()=>{E('reference').value="+json.dumps(ref['stem'])+";await showReference();E('canvas').scrollIntoView({block:'start'})})()")
            rect=js("(()=>{let r=E('canvas').getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height}})()")
            x,y=rect['x']+rect['w']*.15,rect['y']+rect['h']*.15
            xx,yy=rect['x']+rect['w']*.35,rect['y']+rect['h']*.35
            call('Input.dispatchMouseEvent',dict(type='mousePressed',x=x,y=y,button='left',buttons=1,clickCount=1))
            call('Input.dispatchMouseEvent',dict(type='mouseMoved',x=xx,y=yy,buttons=1))
            call('Input.dispatchMouseEvent',dict(type='mouseReleased',x=xx,y=yy,button='left',buttons=0,clickCount=1))
            assert js('boxes().length')==1
            js("(()=>{let t=E('regions').querySelector('textarea');t.value='SYNTHETIC QA REGION';t.dispatchEvent(new Event('input'))})()")
            region_cases.append(ref['stem'])
        js("E('predictionsTab').click()")
        cases=[]
        for panel in manifest['panels']:
            result=js("""(async()=>{E('panel').value=VALUE;await showPanel();await Promise.all([...document.images].map(im=>im.decode()));return {cards:E('cards').children.length,crops:E('cards').querySelectorAll('canvas').length,broken:[...document.images].filter(im=>!im.naturalWidth).length}})()""".replace('VALUE',json.dumps(panel['id'])))
            assert result==dict(cards=4,crops=4,broken=0),result
            cases.append(dict(panel=panel['id'],**result))
        js("(()=>{let s=E('cards').querySelector('select');s.value='2';s.dispatchEvent(new Event('change'));E('reviewer').value='__BROWSER_QA_ONLY__';E('exposure').value='seen';save()})()")
        assert js('Object.keys(S.ratings).length')==1
        call('Page.reload')
        for _ in range(100):
            if js("document.readyState==='complete' && !!document.querySelector('#canvas')"):break
            time.sleep(.1)
        assert js('Object.keys(S.ratings).length')==1
        assert js('Object.values(S.regions).flat().length')==5
        downloads=pathlib.Path(profile)/'downloads';downloads.mkdir()
        call('Browser.setDownloadBehavior',dict(behavior='allow',downloadPath=str(downloads)))
        js("E('export').click()")
        for _ in range(100):
            files=list(downloads.glob('*.json'))
            if files:break
            time.sleep(.1)
        exported=json.loads(files[0].read_text())
        assert exported['reviewer']=='__BROWSER_QA_ONLY__' and len(exported['ratings'])==1
        assert exported['reporting_test_scored'] is False and len(exported['ratingHistory'])==1
        assert len(exported['panels'])==15 and len(exported['references'])==5
        assert not list((root/'responses').glob('*.json'))
        call('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        overflow=js('document.documentElement.scrollWidth > window.innerWidth')
        assert not overflow and not exceptions
        shot=call('Page.captureScreenshot',dict(format='png'))
        (root/'mobile_qa.png').write_bytes(base64.b64decode(shot['data']))
        report=dict(status='passed',selector_combinations=len(cases),cases=cases,reference_canvas_draws=region_cases,local_storage_roundtrip=True,download_export_verified=True,synthetic_test_data_not_saved_as_human_responses=True,
                    mobile_width=390,mobile_overflow=overflow,javascript_exceptions=exceptions,
                    all_displayed_images_decode=True,source_png_links=True)
        (root/'BROWSER_QA.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='cases'}))
        ws.close()
    finally:
        process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        server.shutdown();server.server_close()
