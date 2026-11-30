import csv, json, io
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from collections import defaultdict
import numpy as np, cv2
from PIL import Image, ImageDraw
from utils.spro.image import DefectsConfig, GroundTruthMap
from utils.spro.spro import IMAGE_SIZE
ROOT=Path(__file__).resolve().parent
CATS={'breakfast_box':'早餐盒','juice_bottle':'果汁瓶','pushpins':'图钉','screw_bag':'螺丝袋','splicing_connectors':'连接器'}
def folder(c): return ROOT/'saved_results'/('breakfast_ab' if c=='breakfast_box' else 'ab_'+c)
def records(c):
    groups=defaultdict(list)
    with (folder(c)/'diagnosis/region_differences.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f): groups[row['image']].append(row)
    out=[]
    for name,rows in groups.items():
        a=sum(float(x['spro_A']) for x in rows)/len(rows); b=sum(float(x['spro_B']) for x in rows)/len(rows)
        out.append(dict(image=name,a=a,b=b,delta=b-a,defects=', '.join(dict.fromkeys(x['defect_name'] for x in rows)),regions=len(rows)))
    return out
def preview(c,name):
    base=ROOT/'data/mvtec_loco'/c; stem=Path(name).stem
    cfg=DefectsConfig.create_from_list(json.loads((base/'defects_config.json').read_text(encoding='utf-8')))
    mask=GroundTruthMap.read_from_png_dir(str(base/'ground_truth/logical_anomalies'/stem),cfg).get_or_over_channels()
    diag=json.loads((folder(c)/'diagnosis/diagnosis.json').read_text(encoding='utf-8'))
    orig=Image.open(base/'test/logical_anomalies'/name).convert('RGB').resize((300,300))
    def gray(arr): return Image.fromarray((arr.astype(np.uint8)*255)).convert('RGB').resize((300,300),Image.Resampling.NEAREST)
    panels=[orig,gray(mask)]
    with np.load(folder(c)/'maps/logical_anomalies'/(stem+'.npz')) as f:
        for v in ('A','B'):
            resized=cv2.resize(f[v],IMAGE_SIZE[c],interpolation=cv2.INTER_LINEAR)
            panels.append(gray(resized>diag['variants'][v]['points']['0.01']['threshold']))
    canvas=Image.new('RGB',(1200,335),'white'); draw=ImageDraw.Draw(canvas)
    for i,(panel,label) in enumerate(zip(panels,['Original','Ground truth','A prediction','B prediction'])): canvas.paste(panel,(i*300,35)); draw.text((i*300+8,10),label,fill='black')
    buf=io.BytesIO(); canvas.save(buf,format='PNG'); return buf.getvalue()
PAGE='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>A/B 定位对比</title><style>body{font:15px system-ui;background:#f4f6fa;color:#17253d;max-width:1200px;margin:auto;padding:25px}h1{margin-bottom:6px}p{color:#596a80;line-height:1.6}.box{background:white;border-radius:14px;padding:20px;margin:15px 0;box-shadow:0 3px 18px #182b3c10}select,input{padding:9px;border:1px solid #cbd5e1;border-radius:7px;margin-right:10px}button{border:0;background:#edf3fb;padding:8px;border-radius:6px;cursor:pointer}table{width:100%;border-collapse:collapse}td,th{padding:9px;border-bottom:1px solid #edf1f5;text-align:left}tr[data-i]{cursor:pointer}tr[data-i]:hover{background:#eff6ff}.a{color:#2259ad}.b{color:#bc6230}.scroll{max-height:480px;overflow:auto}img{max-width:100%}small{color:#65758a}</style><h1>五类图片 · A/B 定位对比</h1><p>A 为原版，B 去掉 SMD。选择类别、优劣和图片，查看对应定位结果。</p><div class="box"><select id="cat"></select><select id="filter"><option value="all">全部图片</option><option value="A">A 更好</option><option value="B">B 更好</option><option value="tie">相同</option></select><input id="search" placeholder="搜索图片编号或缺陷"><p id="stats"></p><small>比较依据：逻辑异常图在约 1% 像素 FPR 下的各标注区域 sPRO 平均值；差值为 B−A。A、B 使用各自阈值，相同结果不代表热图完全相同。结构异常和正常图没有纳入逐图排名。</small></div><div class="box"><h2>图片对比</h2><p id="detail">请选择下方图片</p><img id="preview"><p><small>依次为原图、标注区域、A 二值定位图、B 二值定位图；白色为标注或预测区域。阈值由测试集确定，仅供探索，不是部署阈值；sPRO 为饱和覆盖率。</small></p></div><div class="box"><h2>逐图结果</h2><div class="scroll"><table><thead><tr><th>图片</th><th>缺陷</th><th>区域数</th><th>A sPRO</th><th>B sPRO</th><th>B−A</th><th>更好</th></tr></thead><tbody id="rows"></tbody></table></div></div><script>
const cats=__CATS__;const cat=document.querySelector('#cat'),filter=document.querySelector('#filter'),search=document.querySelector('#search');Object.entries(cats).forEach(([k,v])=>cat.add(new Option(v,k)));let data=[];const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const pct=n=>(n*100).toFixed(2)+'%';function winner(x){return Math.abs(x.delta)<1e-10?'tie':x.delta>0?'B':'A'}function render(){let a=data.filter(x=>winner(x)==='A').length,b=data.filter(x=>winner(x)==='B').length;document.querySelector('#stats').textContent=`共 ${data.length} 张 · A 更好 ${a} 张 · B 更好 ${b} 张 · 相同 ${data.length-a-b} 张`;let q=search.value.toLowerCase();let rows=data.filter(x=>(filter.value==='all'||winner(x)===filter.value)&&(x.image+' '+x.defects).toLowerCase().includes(q)).sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta));document.querySelector('#rows').innerHTML=rows.map(x=>`<tr data-i="${esc(x.image)}"><td>${esc(x.image)}</td><td>${esc(x.defects)}</td><td>${x.regions}</td><td>${pct(x.a)}</td><td>${pct(x.b)}</td><td>${(x.delta*100).toFixed(2)} pp</td><td class="${winner(x).toLowerCase()}">${winner(x)==='tie'?'相同':winner(x)}</td></tr>`).join('');document.querySelectorAll('tr[data-i]').forEach(el=>el.onclick=()=>show(el.dataset.i))}function show(id){let x=data.find(t=>t.image===id);document.querySelector('#detail').textContent=`${id} · ${x.defects} · A ${pct(x.a)} / B ${pct(x.b)} · B−A ${(x.delta*100).toFixed(2)} 个百分点`;document.querySelector('#preview').src='/preview?cat='+encodeURIComponent(cat.value)+'&image='+encodeURIComponent(id);document.querySelector('#preview').scrollIntoView({behavior:'smooth',block:'center'})}async function load(){data=await(await fetch('/data?cat='+cat.value)).json();document.querySelector('#preview').removeAttribute('src');document.querySelector('#detail').textContent='请选择下方图片';render()}cat.onchange=load;filter.onchange=render;search.oninput=render;load();</script></html>'''.replace('__CATS__',json.dumps(CATS,ensure_ascii=False))
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(ROOT/'ab_comparison_view'),**kwargs)

    def do_GET(self):
        p=urlsplit(self.path); q=parse_qs(p.query); c=q.get('cat',[''])[0]
        if (ROOT/'ab_comparison_view/union').is_dir() and (p.path=='/' or p.path=='/index.html' or p.path.startswith('/union/')):
            return super().do_GET()
        try:
            if p.path=='/': body=PAGE.encode(); typ='text/html; charset=utf-8'
            elif p.path=='/data' and c in CATS: body=json.dumps(records(c),ensure_ascii=False).encode(); typ='application/json; charset=utf-8'
            elif p.path=='/preview' and c in CATS:
                name=q.get('image',[''])[0]
                if name not in {x['image'] for x in records(c)}: raise ValueError('invalid image')
                body=preview(c,name); typ='image/png'
            else: self.send_error(404); return
            self.send_response(200); self.send_header('Content-Type',typ); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
        except Exception as e: self.send_error(500,str(e))
if __name__=='__main__':
    print('打开 http://127.0.0.1:8765',flush=True); ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()
