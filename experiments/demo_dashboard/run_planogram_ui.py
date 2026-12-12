"""Headless Edge captures on the isolated local QA bundle; user browser stays untouched."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid
from urllib.parse import urlencode, urlsplit


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,default=Path('runs/demo-dashboard-planogram-qa-v1'))
    parser.add_argument('--url',default='http://127.0.0.1:8799/')
    parser.add_argument('--browser',type=Path,default=Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'))
    args=parser.parse_args();root=args.bundle.resolve()
    if urlsplit(args.url).hostname!='127.0.0.1':raise ValueError('Isolated localhost QA only')
    records_path=root/'capture-records.json'
    if records_path.exists():raise ValueError('Preserve earlier captures; use a fresh QA bundle')
    captures=[('order','1440,1800','planogram','order',6),
              ('promotion','1440,1800','planogram','promotion',9),
              ('expiry','1440,1800','planogram','promotion',24),
              ('ambiguous','1440,1800','planogram','ambiguous',9),
              ('narrow','500,2300','planogram','promotion',9),
              ('photo','1440,1200','photo','promotion',9),
              ('video','1440,1200','video','promotion',9)]
    records=[]
    for name,size,view,case,t in captures:
        nonce=uuid.uuid4().hex
        url=args.url+'?'+urlencode({'view':view,'case':case,'time':t,'nonce':nonce})
        screenshot=root/(name+'.png')
        if screenshot.exists():raise ValueError('Preserve existing screenshot')
        command=[str(args.browser),'--headless','--disable-gpu','--no-first-run','--disable-extensions',
                 '--disable-background-networking','--force-device-scale-factor=1','--hide-scrollbars',
                 '--window-size='+size,'--virtual-time-budget=8000','--screenshot='+str(screenshot),
                 '--user-data-dir='+str(root/'profiles'/name),url]
        with (root/(name+'.stdout.log')).open('wb') as out,(root/(name+'.browser.log')).open('wb') as err:
            result=subprocess.run(command,stdout=out,stderr=err,timeout=45,
                                  creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
        records.append({'name':name,'size':size,'view':view,'case':case,'time':t,'nonce':nonce,
                        'exit_code':result.returncode,'expected_checks':50})
        records_path.write_text(json.dumps(records,indent=2),encoding='utf-8')
        deadline=time.monotonic()+30
        while not screenshot.exists() and time.monotonic()<deadline:time.sleep(.1)
        if not screenshot.exists():raise RuntimeError('Browser launcher exited without producing screenshot')
        print(name+': browser exit '+str(result.returncode),flush=True)


if __name__=='__main__':main()
