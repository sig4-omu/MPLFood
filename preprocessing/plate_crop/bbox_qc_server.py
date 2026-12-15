#!/usr/bin/env python3
"""HTML QC + fix tool for the FULL bbox_gt (all adopted captures).

Gallery of every plate bbox (paginated, source-colour-coded) so you can scan all
1711, click any thumbnail to redraw / mark no-plate, and the fix is written to
bbox_corrections.jsonl (override). The gallery reflects edits immediately; run
bbox_merge.py afterwards to refresh the canonical bbox_gt.jsonl.

stdlib only. Open the port in a browser:
  python preprocessing/plate_crop/bbox_qc_server.py            # default port 8001
"""
import http.server, socketserver, json, os, re, datetime, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MPLFOOD_RAW", "/data/datasets")
GT = os.environ.get("GT", os.path.join(HERE, "_out/yolo_bbox/bbox_gt.jsonl"))
CORR = os.environ.get("CORR", os.path.join(HERE, "bbox_corrections.jsonl"))
PORT = int(os.environ.get("PORT", "8001"))

def load_jsonl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

GT_ROWS = load_jsonl(GT)

def corrections_map():
    m = {}
    for r in load_jsonl(CORR):
        m[r["capture_id"]] = r
    return m

HTML = r"""<!doctype html><html><head><meta charset=utf-8><title>bbox QC</title><style>
 body{font-family:system-ui,sans-serif;margin:0;background:#1b1b1b;color:#eee}
 #bar{padding:8px 12px;background:#111;position:sticky;top:0;z-index:5;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
 #bar b{color:#9cf} button,select{padding:5px 9px;cursor:pointer}
 #grid{display:grid;grid-template-columns:repeat(10,1fr);gap:4px;padding:8px}
 .cell{position:relative;cursor:pointer;border:2px solid #333}
 .cell canvas{display:block;width:100%}
 .cell .lab{font-size:10px;padding:1px 2px;color:#000;white-space:nowrap;overflow:hidden}
 .cell.edited{outline:2px solid #fc6}
 #editor{display:none;position:fixed;inset:0;background:rgba(0,0,0,.92);z-index:10;padding:10px;overflow:auto}
 #editor canvas{border:1px solid #666;cursor:crosshair;background:#000}
 #ed_meta{font-size:13px;margin:6px 0}
 .src_human{background:#f04040}.src_yolo_lowconf{background:#fa9a28}.src_yolo_multi{background:#3c78f0}.src_yolo{background:#3cc85a}.src_none{background:#999}
</style></head><body>
<div id=bar>
 <span id=prog></span>
 <button onclick="pg(-1)">◀</button><span id=pgn></span><button onclick="pg(1)">▶</button>
 filter:<select id=flt onchange="render()"><option value=all>all</option>
   <option value=noisy>noisy (all)</option><option value=fixed>fixed</option>
   <option value=noise_1>noise_1</option><option value=noise_2>noise_2</option>
   <option value=noise_3>noise_3</option><option value=noise_4>noise_4 (tilt)</option>
   <option value=noise_5>noise_5</option>
   <option value=human>human</option><option value=yolo_lowconf>low-conf</option>
   <option value=yolo_multi>multi</option><option value=yolo>auto</option>
   <option value=edited>edited</option></select>
 view:<select id=vmode onchange="render()"><option value=overlay>overlay+bbox</option><option value=crop>crop preview</option></select>
 margin:<input id=mg type=number value=5 min=0 max=50 step=1 style=width:48px onchange="render()">%
 <span id=msg></span>
 <span style=margin-left:auto;font-size:12px>click a tile to fix · run bbox_merge.py after</span>
</div>
<div id=grid></div>
<div id=editor>
 <div id=ed_meta></div>
 <canvas id=ecv width=720 height=540></canvas>
 <div style=margin-top:8px>
   <button onclick="esave('corrected')">Save box (S)</button>
   <button onclick="esave('no_plate')">No plate (N)</button>
   <button onclick="closeEd()">Back (Esc)</button>
   <span style=margin-left:10px;color:#fc6>box the PLATE outer edge only</span>
 </div>
</div>
<script>
let items=[], PER=50, page=0, view=[], eIdx=-1, rect=null, drawing=false, scale=1, eimg=new Image();
const grid=document.getElementById('grid'), ed=document.getElementById('editor'), ecv=document.getElementById('ecv'), ectx=ecv.getContext('2d');
async function boot(){ items=await (await fetch('/api/items')).json(); render(); }
function filtered(){ const f=document.getElementById('flt').value;
  if(f==='all')return items;
  if(f==='edited')return items.filter(i=>i.edited);
  if(f==='fixed'||f==='noisy')return items.filter(i=>i.condition===f);
  if(f.startsWith('noise_'))return items.filter(i=>('noise_'+i.noise_k)===f);
  return items.filter(i=>i.bbox_source===f); }
function pg(d){ const n=Math.ceil(view.length/PER); page=Math.max(0,Math.min(n-1,page+d)); paint(); }
function render(){ view=filtered(); page=0; paint(); }
function paint(){ const n=Math.max(1,Math.ceil(view.length/PER));
  document.getElementById('prog').innerHTML=`<b>${view.length}</b> items · edited ${items.filter(i=>i.edited).length}`;
  document.getElementById('pgn').textContent=` ${page+1}/${n} `;
  grid.innerHTML=''; const slice=view.slice(page*PER,page*PER+PER);
  const mode=document.getElementById('vmode').value, mg=(+document.getElementById('mg').value||0)/100;
  for(const it of slice){ const c=document.createElement('div'); c.className='cell'+(it.edited?' edited':'');
    const cv=document.createElement('canvas'); cv.width=200; cv.height=(mode==='crop')?200:150; c.appendChild(cv);
    const lab=document.createElement('div'); lab.className='lab src_'+(it.bbox_source||'none');
    lab.textContent=it.sample_id.slice(0,26); c.appendChild(lab);
    c.onclick=()=>openEd(it); grid.appendChild(c);
    const im=new Image(); im.onload=()=>{ const ctx=cv.getContext('2d');
      if(mode==='crop' && it.bbox){ // 15% margin -> square -> fill cell (black pad outside image)
        const b=it.bbox, cx=(b[0]+b[2])/2, cy=(b[1]+b[3])/2;
        const w=(b[2]-b[0])*(1+2*mg), h=(b[3]-b[1])*(1+2*mg), s=Math.max(w,h), x0=cx-s/2, y0=cy-s/2;
        const sc=cv.width/s; ctx.fillStyle='#000'; ctx.fillRect(0,0,cv.width,cv.height);
        ctx.drawImage(im, -x0*sc, -y0*sc, im.naturalWidth*sc, im.naturalHeight*sc);
        ctx.strokeStyle='#3cff3c';ctx.lineWidth=1;ctx.strokeRect((b[0]-x0)*sc,(b[1]-y0)*sc,(b[2]-b[0])*sc,(b[3]-b[1])*sc);
      } else { ctx.drawImage(im,0,0,cv.width,cv.height);
        if(it.bbox){const sx=cv.width/im.naturalWidth,sy=cv.height/im.naturalHeight;ctx.strokeStyle='#3cff3c';ctx.lineWidth=2;
          ctx.strokeRect(it.bbox[0]*sx,it.bbox[1]*sy,(it.bbox[2]-it.bbox[0])*sx,(it.bbox[3]-it.bbox[1])*sy);} } };
    im.src='/img?path='+encodeURIComponent(it.path); }
}
function openEd(it){ eIdx=items.indexOf(it); ed.style.display='block';
  document.getElementById('ed_meta').innerHTML=`<b>${it.sample_id}</b> · ${it.bbox_source} · ${it.condition||''}`;
  rect=it.bbox?it.bbox.slice():null; eimg.onload=edraw; eimg.src='/img?path='+encodeURIComponent(it.path);
  scale=ecv.width/(it.img_wh?it.img_wh[0]:640); ecv.height=Math.round((it.img_wh?it.img_wh[1]:480)*scale); }
function edraw(){ ectx.clearRect(0,0,ecv.width,ecv.height); ectx.drawImage(eimg,0,0,ecv.width,ecv.height);
  if(rect){ectx.strokeStyle='#3cff3c';ectx.lineWidth=2;ectx.strokeRect(rect[0]*scale,rect[1]*scale,(rect[2]-rect[0])*scale,(rect[3]-rect[1])*scale);} }
let sx0,sy0;
ecv.onmousedown=e=>{const r=ecv.getBoundingClientRect();sx0=(e.clientX-r.left)/scale;sy0=(e.clientY-r.top)/scale;drawing=true;};
ecv.onmousemove=e=>{if(!drawing)return;const r=ecv.getBoundingClientRect();let x=(e.clientX-r.left)/scale,y=(e.clientY-r.top)/scale;
  rect=[Math.round(Math.min(sx0,x)),Math.round(Math.min(sy0,y)),Math.round(Math.max(sx0,x)),Math.round(Math.max(sy0,y))];edraw();};
ecv.onmouseup=()=>drawing=false;
async function esave(action){ const it=items[eIdx]; let bbox=action==='no_plate'?null:rect;
  if(action!=='no_plate'&&!bbox){document.getElementById('msg').textContent='draw a box';return;}
  await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({capture_id:it.capture_id,path:it.path,bbox_xyxy:bbox,action:action})});
  it.bbox=bbox; it.bbox_source='human'; it.edited=true; closeEd(); paint(); document.getElementById('msg').textContent='saved'; }
function closeEd(){ ed.style.display='none'; eIdx=-1; }
document.onkeydown=e=>{ if(ed.style.display==='block'){ if(e.key==='s')esave('corrected'); else if(e.key==='n')esave('no_plate'); else if(e.key==='Escape')closeEd(); }
  else { if(e.key==='ArrowRight')pg(1); else if(e.key==='ArrowLeft')pg(-1); } };
boot();
</script></body></html>"""

class H(http.server.BaseHTTPRequestHandler):
    def _s(self, code, body, ct="application/json"):
        self.send_response(code); self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/":
            return self._s(200, HTML.encode(), "text/html; charset=utf-8")
        if u.path == "/api/items":
            corr = corrections_map(); out = []
            for r in GT_ROWS:
                c = corr.get(r["capture_id"])
                bbox = (c.get("bbox_xyxy") if c else r.get("bbox_xyxy"))
                mk = re.search(r"noise_(\d+)", r["sample_id"])
                out.append({"capture_id": r["capture_id"], "path": r["path"], "sample_id": r["sample_id"],
                            "condition": r.get("condition"), "img_wh": r.get("img_wh"),
                            "noise_k": mk.group(1) if mk else None,
                            "bbox": bbox, "bbox_source": "human" if c else r.get("bbox_source"),
                            "edited": c is not None})
            return self._s(200, json.dumps(out).encode())
        if u.path == "/img":
            rel = urllib.parse.parse_qs(u.query).get("path", [""])[0]
            fp = os.path.normpath(os.path.join(ROOT, rel))
            if not fp.startswith(os.path.normpath(ROOT)) or not os.path.isfile(fp):
                return self._s(404, b"x", "text/plain")
            with open(fp, "rb") as f: return self._s(200, f.read(), "image/png")
        return self._s(404, b"x", "text/plain")
    def do_POST(self):
        if urllib.parse.urlparse(self.path).path != "/api/save": return self._s(404, b"", "text/plain")
        n = int(self.headers.get("Content-Length", 0)); d = json.loads(self.rfile.read(n) or b"{}")
        rec = {"capture_id": d["capture_id"], "path": d.get("path"), "bbox_xyxy": d.get("bbox_xyxy"),
               "action": d.get("action"), "source": "human",
               "verified_at": datetime.datetime.utcnow().isoformat() + "Z"}
        with open(CORR, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return self._s(200, b'{"ok":true}')
    def log_message(self, *a): pass

if __name__ == "__main__":
    print(f"bbox_gt: {GT} ({len(GT_ROWS)} items) · corrections -> {CORR}")
    print(f"open http://localhost:{PORT}/  (gallery; click a tile to fix; run bbox_merge.py after)")
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("0.0.0.0", PORT), H) as s:
        s.serve_forever()
