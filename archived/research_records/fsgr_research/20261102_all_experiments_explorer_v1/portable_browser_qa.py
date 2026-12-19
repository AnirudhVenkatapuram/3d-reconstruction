"""Exercise the local report, filters, data rows and image links in Chromium."""
import base64,functools,http.server,json,pathlib,subprocess,tempfile,threading,time,urllib.request
import websocket

root=pathlib.Path('/scratch/qzf7nj/wriva/report_downloads/fsgr_experiment_explorer_20261102')
qa_out=pathlib.Path(__file__).resolve().parent
class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(root)))
threading.Thread(target=server.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory(prefix='fsgr_all_qa_') as profile:
    process=subprocess.Popen(['/usr/bin/chromium-browser','--headless','--no-sandbox','--disable-gpu',
        '--disable-extensions','--no-proxy-server','--remote-allow-origins=*','--remote-debugging-port=0',
        '--user-data-dir='+profile,'about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        portfile=pathlib.Path(profile)/'DevToolsActivePort'
        for _ in range(150):
            if portfile.exists():break
            time.sleep(.1)
        port=portfile.read_text().splitlines()[0]
        tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+port+'/json'))
        page=next(t for t in tabs if t['type']=='page')
        ws=websocket.create_connection(page['webSocketDebuggerUrl'],timeout=60)
        next_id=0;exceptions=[]
        def call(method,params=None):
            global next_id
            next_id+=1;target=next_id;ws.send(json.dumps(dict(id=target,method=method,params=params or {})))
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
        call('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1080,deviceScaleFactor=1,mobile=False))
        call('Network.enable');call('Network.setBlockedURLs',dict(urls=['http://*','https://*']))
        call('Page.navigate',dict(url=(root/'index.html').as_uri()))
        for _ in range(250):
            if js('document.readyState==="complete" && !!window.EXPLORER'):break
            time.sleep(.1)
        assert js('!!window.EXPLORER'),exceptions
        data=json.loads((root/'DATA.json').read_text());checks=[]
        assert js('EXPLORER.R.length')==len(data['rows'])
        for tab in ['overview','campaign','ledger','matrix','visual','coverage']:
            js(f'EXPLORER.showPage({json.dumps(tab)})')
            assert js(f'document.querySelector(".page.active").id')==tab
            checks.append('tab:'+tab)
        assert js('document.querySelectorAll("#campaigntable tbody tr").length')==94
        js('EXPLORER.showPage("ledger");document.getElementById("pagesize").value="1000";document.getElementById("pagesize").onchange()')
        assert js('document.querySelectorAll("#runtable tbody tr").length')==min(1000,len(data['rows']))
        for capture in ['t02','t04']:
            js(f'document.getElementById("capture").value={json.dumps(capture)};EXPLORER.applyFilters()')
            expected=sum(r['capture']==capture for r in data['rows'])
            assert js('document.getElementById("ledgercount").textContent').startswith(str(expected)+' ')
            checks.append('filter:'+capture)
        js('document.getElementById("reset").click();document.getElementById("seed").value="43";EXPLORER.applyFilters()')
        assert js('document.getElementById("ledgercount").textContent').startswith(str(sum(r['seed']==43 for r in data['rows']))+' ')
        js('document.getElementById("reset").click();document.getElementById("search").value="quota_shifted";EXPLORER.applyFilters()')
        assert js('document.querySelectorAll("#runtable tbody tr").length')>0
        # Render every detail view to check missing-field handling and every source hyperlink.
        result=js('''(()=>{let n=0;for(let r of EXPLORER.R){EXPLORER.detail(r.id);if(document.getElementById('detail').classList.contains('hidden'))throw Error(r.id);n++}return n})()''')
        assert result==len(data['rows']);checks.append('all_details:'+str(result))
        js('document.getElementById("matrixmode").value="consistent";EXPLORER.renderMatrix()')
        assert js('document.querySelectorAll("#matrixtable tbody tr").length')==sum(s['all_seed_wins'] for s in data['summary'])
        cases=[]
        # Every available AUTH94 model plus representative historical/diagnostic runs.
        candidates=[r for r in data['rows'] if r['auth94'] and any(x.get('pred') for x in r['images'])]
        others=[r for r in data['rows'] if not r['auth94'] and any(x.get('pred') for x in r['images'])]
        candidates+=others[::max(1,len(others)//20)]
        for r in candidates:
            result=js('''(async()=>{EXPLORER.selectVisual(ID);let select=document.getElementById('v_view');select.value=select.options[select.options.length-1].value;select.onchange();await Promise.all([...document.querySelectorAll('#imagegrid img')].map(im=>im.decode()));return {images:document.querySelectorAll('#imagegrid img').length,broken:[...document.querySelectorAll('#imagegrid img')].filter(im=>!im.naturalWidth).length}})()'''.replace('ID',json.dumps(r['id'])))
            assert result['images']>=1 and result['broken']==0,(r['id'],result)
            cases.append(dict(id=r['id'],**result))
        for r in data['rows']:
            for s in r['sources']:
                assert (root/s['href']).is_file(),s
        call('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        for tab in ['overview','campaign','ledger','matrix','visual','coverage']:
            js(f'EXPLORER.showPage({json.dumps(tab)})')
            assert not js('document.documentElement.scrollWidth>window.innerWidth'),tab
        call('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1080,deviceScaleFactor=1,mobile=False))
        js('EXPLORER.showPage("overview");window.scrollTo(0,0)')
        shot=call('Page.captureScreenshot',dict(format='png'))
        (qa_out/'portable_overview_desktop.png').write_bytes(base64.b64decode(shot['data']))
        assert not exceptions,exceptions
        report=dict(status='passed',portable_bundle=True,file_url_mode=True,http_https_blocked=True,checks=checks,detail_rows=result if isinstance(result,int) else len(data['rows']),
            image_cases=cases,mobile_width=390,mobile_all_tabs_no_overflow=True,javascript_exceptions=exceptions,
            source_links_checked=True)
        (qa_out/'PORTABLE_BROWSER_QA.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='image_cases'}));print('image cases',len(cases))
        ws.close()
    finally:
        process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        server.shutdown();server.server_close()
