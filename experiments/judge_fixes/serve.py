"""Loopback-only evidence viewer and synthetic POS what-if demo."""
import json
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from experiments.end_to_end.photo_video import ROOT,read
from shelf_audit.operations import rank_tasks

RUN=ROOT/'runs/judge-fixes-v3'

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(RUN),**kwargs)
    def do_GET(self):
        parsed=urlparse(self.path)
        if parsed.path!='/rank':return super().do_GET()
        data=read(ROOT/'runs/judge-fixes-v2/pos-inputs.json')
        q=parse_qs(parsed.query)
        try:
            for sku in ('cola','tea','milk','biscuits'):
                record=data['records']['demo:'+sku]
                if sku+'_rate' in q:record['units_per_hour']=float(q[sku+'_rate'][0])
                if sku+'_minutes' in q:
                    minutes=float(q[sku+'_minutes'][0])
                    if minutes<0 or minutes>120:raise ValueError('Choose0to120minutes')
                    next(t for t in data['tasks'] if t['sku']=='demo:'+sku)['absence_since_utc']=data['now']-minutes*60
            payload=json.dumps(rank_tasks(data['tasks'],data['records'],data['now'],synthetic=True),allow_nan=False).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        except (ValueError,KeyError) as error:
            self.send_response(400);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(json.dumps({'error':str(error)}).encode())

def make_demo():
    destination=RUN/'demo.html'
    if destination.exists():raise ValueError('Preserve demo')
    base=(RUN/'review.html').read_text(encoding='utf-8')
    interactive='''<h2>Try the POS ranking yourself (synthetic)</h2><p>Change a sales rate or the time missing. The same task-ranking code will recompute the queue. Example: lower cola to 1 unit/hour and tea should move ahead.</p><div id="controls" style="display:flex;flex-wrap:wrap;gap:24px"></div><p id="error" role="status"></p><table><thead><tr><th>Rank / bin</th><th>Product</th><th>Minutes missing</th><th>₹ sales at risk</th><th>₹ margin score</th><th>What to check</th></tr></thead><tbody id="live"></tbody></table><script>
const initial={cola:[20,30],tea:[2,60],milk:[30,20],biscuits:[4,15]};
const controls=document.getElementById('controls');
for(const [sku,[rate,minutes]] of Object.entries(initial)){
 const group=document.createElement('div');group.style.background='white';group.style.padding='16px';
 const title=document.createElement('strong');title.textContent=sku;group.append(title);
 for(const [key,value,label,max] of [['rate',rate,'Units per hour',200],['minutes',minutes,'Minutes missing',120]]){
  const line=document.createElement('label');line.style.display='block';line.style.marginTop='12px';line.textContent=label+' ';
  const input=document.createElement('input');input.id=sku+'_'+key;input.type='number';input.min='0';input.max=String(max);input.step='1';input.value=String(value);input.style.width='70px';input.addEventListener('change',refresh);line.append(input);group.append(line);
 }controls.append(group);
}
async function refresh(){
 const query=new URLSearchParams();for(const sku of Object.keys(initial))for(const key of ['rate','minutes'])query.set(sku+'_'+key,document.getElementById(sku+'_'+key).value);
 try{const response=await fetch('/rank?'+query);const rows=await response.json();if(!response.ok)throw new Error(rows.error);const body=document.getElementById('live');body.replaceChildren();rows.forEach((r,i)=>{const tr=document.createElement('tr');for(const v of [String(i+1)+' / '+r.zone,r.sku.replace('demo:',''),r.empty_minutes,r.revenue_at_risk_rupees??'Hold',r.urgency_score??'Data stale',r.cause_checks.join('; ')]){const td=document.createElement('td');td.textContent=String(v);tr.append(td);}body.append(tr);});document.getElementById('error').textContent='Synthetic inputs. Cause checks are hypotheses; sales at risk is not measured lost sales.';}catch(e){document.getElementById('error').textContent=e.message;}
}refresh();</script>'''
    destination.write_text(base+interactive,encoding='utf-8')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8798);args=parser.parse_args()
    if not (RUN/'demo.html').exists():make_demo()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'ShelfOps evidence and synthetic POS demo: http://127.0.0.1:{args.port}/demo.html',flush=True)
    server.serve_forever()
