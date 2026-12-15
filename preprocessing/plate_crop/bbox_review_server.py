#!/usr/bin/env python3
"""Lightweight, dependency-free plate-bbox review tool for plate-crop.

Reads the manual queue (manual_border / manual_nobox) produced by bbox_select.py,
shows each capture with its best-effort YOLO box prefilled, and lets you Accept it
as-is, redraw the rectangle, or mark "no plate". Corrections are written to
bbox_corrections.jsonl (tracked) and later merged: bbox_gt = bbox_auto UNION
corrections.

stdlib only. Run on the host or in the container and open the port in a browser:

  python preprocessing/plate_crop/bbox_review_server.py        # default port 8000
  MPLFOOD_RAW=/path/to/MPLFood_raw PORT=8000 python .../bbox_review_server.py
"""
import http.server, socketserver, json, os, datetime, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MPLFOOD_RAW", "/data/datasets")
QUEUE = os.environ.get("QUEUE", os.path.join(HERE, "_out/yolo_bbox/manual_queue.jsonl"))
CORR = os.environ.get("CORR", os.path.join(HERE, "bbox_corrections.jsonl"))
PORT = int(os.environ.get("PORT", "8000"))

def load_jsonl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

QUEUE_ITEMS = load_jsonl(QUEUE)

def corrections_map():
    m = {}
    for r in load_jsonl(CORR):            # last write per capture_id wins
        m[r["capture_id"]] = r
    return m

HTML = """<!doctype html><html><head><meta charset=utf-8><title>plate-crop bbox review</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#222;color:#eee}
 #bar{padding:8px 12px;background:#111;position:sticky;top:0;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
 #bar b{color:#9cf} button{padding:6px 10px;font-size:14px;cursor:pointer}
 #wrap{display:flex;gap:16px;padding:12px}
 #cvs{border:1px solid #555;cursor:crosshair;background:#000}
 #meta{font-size:13px;line-height:1.7} .k{color:#9cf}
 .ok{color:#6f6}.warn{color:#fc6}
</style></head><body>
<div id=bar>
  <span id=prog></span>
  <button onclick="go(-1)">◀ Prev</button>
  <button onclick="save('accepted')" title="A">Accept as-is (A)</button>
  <button onclick="save('corrected')" title="S">Save drawn box (S)</button>
  <button onclick="save('no_plate')" title="N">No plate (N)</button>
  <button onclick="go(1)">Skip ▶</button>
  <span id=msg></span>
</div>
<div id=wrap>
  <canvas id=cvs width=720 height=540></canvas>
  <div id=meta></div>
</div>
<script>
let items=[], idx=0, img=new Image(), rect=null, drawing=false, scale=1, W=0,H=0;
const cvs=document.getElementById('cvs'), ctx=cvs.getContext('2d');
async function boot(){ items=await (await fetch('/api/items')).json();
  idx=items.findIndex(i=>!i.done); if(idx<0)idx=0; show(); }
function show(){ if(!items.length)return; const it=items[idx];
  document.getElementById('prog').innerHTML=`<b>${idx+1}/${items.length}</b> done:${items.filter(i=>i.done).length}`;
  document.getElementById('meta').innerHTML=
    `<div><span class=k>capture</span> ${it.capture_id}</div>
     <div><span class=k>status</span> ${it.status} &nbsp; <span class=k>cond</span> ${it.condition||''}</div>
     <div><span class=k>recipe</span> ${it.recipe_id} <span class=k>plate</span> ${it.plate_id} <span class=k>subset</span> ${it.subset}</div>
     <div><span class=k>conf</span> ${it.conf}</div>
     <div>${it.done?'<span class=ok>done ('+it.action+')</span>':'<span class=warn>not done</span>'}</div>
     <div style=margin-top:8px>A accept · S save drawn · N no-plate · ←/→ nav</div>
     <div class=warn style=margin-top:8px>Policy: box the PLATE outer edge only — ignore food hanging over the edge (margin handles it). See bbox_policy.md</div>`;
  W=it.img_wh?it.img_wh[0]:640; H=it.img_wh?it.img_wh[1]:480;
  scale=cvs.width/W; cvs.height=Math.round(H*scale);
  rect = it.correction_bbox || it.bbox_xyxy || null;   // prefer prior correction, else YOLO box
  img.onload=draw; img.src='/img?path='+encodeURIComponent(it.path); }
function draw(){ ctx.clearRect(0,0,cvs.width,cvs.height);
  ctx.drawImage(img,0,0,cvs.width,cvs.height);
  if(rect){ ctx.strokeStyle='#f33';ctx.lineWidth=2;
    ctx.strokeRect(rect[0]*scale,rect[1]*scale,(rect[2]-rect[0])*scale,(rect[3]-rect[1])*scale);} }
let sx,sy;
cvs.onmousedown=e=>{const r=cvs.getBoundingClientRect();sx=(e.clientX-r.left)/scale;sy=(e.clientY-r.top)/scale;drawing=true;};
cvs.onmousemove=e=>{ if(!drawing)return; const r=cvs.getBoundingClientRect();
  let x=(e.clientX-r.left)/scale,y=(e.clientY-r.top)/scale;
  rect=[Math.round(Math.min(sx,x)),Math.round(Math.min(sy,y)),Math.round(Math.max(sx,x)),Math.round(Math.max(sy,y))];draw();};
cvs.onmouseup=()=>drawing=false;
async function save(action){ const it=items[idx];
  let bbox = action==='no_plate' ? null : rect;
  if(action!=='no_plate' && !bbox){ document.getElementById('msg').textContent='draw a box first'; return; }
  await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({capture_id:it.capture_id,path:it.path,bbox_xyxy:bbox,action:action})});
  it.done=true; it.action=action; it.correction_bbox=bbox;
  document.getElementById('msg').textContent='saved'; go(1); }
function go(d){ idx=Math.max(0,Math.min(items.length-1,idx+d)); document.getElementById('msg').textContent=''; show(); }
document.onkeydown=e=>{ if(e.key==='a')save('accepted'); else if(e.key==='s')save('corrected');
  else if(e.key==='n')save('no_plate'); else if(e.key==='ArrowRight')go(1); else if(e.key==='ArrowLeft')go(-1); };
boot();
</script></body></html>"""

class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/":
            return self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
        if u.path == "/api/items":
            done = corrections_map()
            out = []
            for it in QUEUE_ITEMS:
                cid = it["capture_id"]; c = done.get(cid)
                out.append({**it, "done": c is not None,
                            "action": c.get("action") if c else None,
                            "correction_bbox": c.get("bbox_xyxy") if c else None})
            return self._send(200, json.dumps(out).encode())
        if u.path == "/img":
            rel = urllib.parse.parse_qs(u.query).get("path", [""])[0]
            fp = os.path.normpath(os.path.join(ROOT, rel))
            if not fp.startswith(os.path.normpath(ROOT)) or not os.path.isfile(fp):
                return self._send(404, b"not found", "text/plain")
            with open(fp, "rb") as f:
                return self._send(200, f.read(), "image/png")
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path != "/api/save":
            return self._send(404, b"", "text/plain")
        n = int(self.headers.get("Content-Length", 0))
        d = json.loads(self.rfile.read(n) or b"{}")
        rec = {"capture_id": d["capture_id"], "path": d.get("path"),
               "bbox_xyxy": d.get("bbox_xyxy"), "action": d.get("action"),
               "source": "human", "verified_at": datetime.datetime.utcnow().isoformat() + "Z"}
        with open(CORR, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return self._send(200, json.dumps({"ok": True}).encode())

    def log_message(self, *a): pass

if __name__ == "__main__":
    print(f"queue: {QUEUE} ({len(QUEUE_ITEMS)} items)")
    print(f"dataset root: {ROOT}")
    print(f"corrections -> {CORR}")
    print(f"open http://localhost:{PORT}/")
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("0.0.0.0", PORT), Handler) as httpd:
        httpd.serve_forever()
