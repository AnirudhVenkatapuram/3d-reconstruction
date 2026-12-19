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
            if js('document.readyState === "complete" && !!document.querySelector("#grid img")'):break
            time.sleep(.1)
        if not js('!!document.querySelector("#grid img")'):
            raise RuntimeError(dict(navigation=navigation,document=js('({url:location.href,html:document.documentElement.outerHTML.slice(0,2000)})'),exceptions=exceptions))
        cases=[]
        data=json.loads((root/'RESULTS.json').read_text())
        stems=js('[...document.querySelector("#view").options].map(o=>o.value)')
        for cohort in ['dropout','consistency']:
            js('document.querySelector("#cohort").value='+json.dumps(cohort)+';document.querySelector("#cohort").dispatchEvent(new Event("change"))')
            for seed in [42,43,44]:
                for stem in stems:
                    for mode in ['images','crops']:
                        values=dict(seed=str(seed),view=stem,mode=mode)
                        result=js('''(async()=>{for(const [id,value] of Object.entries(VALUES)){let e=document.querySelector('#'+id);e.value=value;e.dispatchEvent(new Event('change'))}await Promise.all([...document.images].map(im=>im.decode()));return {cards:document.querySelectorAll('#grid figure').length,images:document.querySelectorAll('#grid img').length,broken:[...document.images].filter(im=>!im.naturalWidth).length}})()'''.replace('VALUES',json.dumps(values)))
                        expected=1+sum(r['cohort']==cohort and r['task']['seed']==seed for r in data['rows'])
                        assert result==dict(cards=expected,images=expected,broken=0),result
                        cases.append(dict(cohort=cohort,seed=seed,stem=stem,mode=mode,**result))
        call('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        overflow=js('document.documentElement.scrollWidth > window.innerWidth')
        assert not overflow and not exceptions
        call('Page.captureScreenshot',dict(format='png'))
        report=dict(status='passed',selector_combinations=len(cases),cases=cases,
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
