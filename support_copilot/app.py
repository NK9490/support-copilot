import logging
import os
import threading
import webbrowser
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import rag

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("copilot")
OPEN_BROWSER = False  # set to True when started with `python app.py`
URL = "http://127.0.0.1:8000"


@asynccontextmanager
async def lifespan(app):
    log.info("Loading embedding model and building index (first run downloads ~90 MB)...")
    rag.get_retriever()
    log.info("Ready. Open %s", URL)
    if OPEN_BROWSER:
        threading.Timer(0.5, lambda: webbrowser.open(URL)).start()
    yield


app = FastAPI(title="Policy-Aware Support Copilot", lifespan=lifespan)


class Question(BaseModel):
    question: str


@app.post("/ask")
def ask(q: Question):
    log.info("question: %s", q.question)
    try:
        return rag.answer(q.question)
    except Exception as e:
        log.exception("ask failed")
        return {"answer": f"Something went wrong: {type(e).__name__}: {e}", "sources": []}


@app.get("/documents")
def documents():
    retriever = rag.get_retriever()
    counts = {}
    for c in retriever.chunks:
        counts[c["source"]] = counts.get(c["source"], 0) + 1
    names = sorted(n for n in os.listdir(rag.DOCS_DIR) if n.lower().endswith(rag.ALLOWED))
    return {"files": [{"name": n, "chunks": counts.get(n, 0)} for n in names]}


@app.post("/upload")
async def upload(request: Request, name: str):
    name = os.path.basename(name)
    if not name.lower().endswith(rag.ALLOWED):
        raise HTTPException(400, "Only .pdf, .txt and .md files are supported.")
    data = await request.body()
    if not data or len(data) > 15 * 1024 * 1024:
        raise HTTPException(400, "File is empty or larger than 15 MB.")
    os.makedirs(rag.DOCS_DIR, exist_ok=True)
    with open(os.path.join(rag.DOCS_DIR, name), "wb") as f:
        f.write(data)
    rag.get_retriever().reload()
    return documents()


@app.post("/delete")
def delete(name: str):
    path = os.path.join(rag.DOCS_DIR, os.path.basename(name))
    if os.path.isfile(path):
        os.remove(path)
        rag.get_retriever().reload()
    return documents()


PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Support Copilot</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,Segoe UI,sans-serif;background:#f1f5f4;color:#16231f}
.wrap{max-width:720px;margin:0 auto;padding:40px 18px}
h1{margin:0 0 4px;font-size:28px}
.sub{color:#55645f;margin:0 0 22px}
.card{background:#fff;border:1px solid #d6ddd8;border-radius:14px;padding:20px;margin-bottom:16px}
.row{display:flex;gap:10px}
input[type=text]{flex:1;padding:13px 14px;font-size:16px;border:1px solid #b9c5bf;border-radius:10px}
button.go{padding:13px 22px;font-size:16px;border:0;border-radius:10px;background:#0f766e;color:#fff;cursor:pointer}
button.go:disabled{opacity:.6;cursor:wait}
.chips{margin-top:12px;display:flex;flex-wrap:wrap;gap:8px}
.chip{font-size:14px;padding:6px 12px;border-radius:99px;border:1px solid #b9c5bf;background:#f8faf9;cursor:pointer}
#answer{margin-top:20px;font-size:17px;line-height:1.55;white-space:pre-wrap}
#sources{margin-top:14px;font-size:14px;color:#55645f}
.src{display:inline-block;margin:4px 6px 0 0;padding:4px 10px;background:#e3efec;color:#0f766e;border-radius:8px}
.err{color:#b42318}
h2{font-size:17px;margin:0 0 10px}
.file{display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-top:1px solid #e3e9e6;font-size:15px}
.file small{color:#55645f}
.file a{color:#b42318;cursor:pointer;font-size:14px}
label.up{display:inline-block;margin-top:12px;padding:10px 16px;border:1px dashed #0f766e;color:#0f766e;border-radius:10px;cursor:pointer}
</style></head><body><div class="wrap">
<h1>Support Copilot</h1>
<p class="sub">Ask a question. Answers come only from the documents listed below, with the section cited.</p>
<div class="card">
  <div class="row"><input type="text" id="q" placeholder="Ask something about your documents" autofocus>
  <button class="go" id="btn">Ask</button></div>
  <div class="chips" id="chips"></div>
  <div id="answer"></div><div id="sources"></div>
</div>
<div class="card">
  <h2>Documents</h2><div id="files"></div>
  <label class="up">Upload a PDF, TXT or MD file<input type="file" id="file" accept=".pdf,.txt,.md" hidden></label>
  <div id="upmsg" style="margin-top:8px;font-size:14px"></div>
</div>
</div>
<script>
const q=document.getElementById('q'),btn=document.getElementById('btn'),ans=document.getElementById('answer'),src=document.getElementById('sources');
const examples=['Can I return an opened item?','How long does express shipping take?','Does the warranty cover water damage?','Do you sell laptops?'];
function showChips(on){const box=document.getElementById('chips');box.textContent='';if(!on)return;
  examples.forEach(t=>{const c=document.createElement('span');c.className='chip';c.textContent=t;c.onclick=()=>{q.value=t;ask()};box.appendChild(c)})}
async function ask(){
  const text=q.value.trim(); if(!text) return;
  btn.disabled=true; ans.className=''; ans.textContent='Searching the documents...'; src.textContent='';
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:text})});
    if(!r.ok) throw new Error('Server error. Check the terminal window for details.');
    const d=await r.json();
    ans.textContent=d.answer;
    d.sources.forEach(s=>{const b=document.createElement('span');b.className='src';b.textContent=s.source+' / '+s.section+' ('+s.score+')';src.appendChild(b)});
  }catch(e){ans.className='err';ans.textContent=e.message}
  btn.disabled=false;
}
function renderFiles(d){
  const box=document.getElementById('files');box.textContent='';
  d.files.forEach(f=>{
    const row=document.createElement('div');row.className='file';
    const left=document.createElement('span');left.textContent=f.name+' ';
    const sm=document.createElement('small');sm.textContent=f.chunks?('('+f.chunks+' sections)'):'(no readable text found; scanned PDFs are not supported)';left.appendChild(sm);
    const del=document.createElement('a');del.textContent='Remove';del.onclick=async()=>{renderFiles(await (await fetch('/delete?name='+encodeURIComponent(f.name),{method:'POST'})).json())};
    row.appendChild(left);row.appendChild(del);box.appendChild(row)});
  showChips(d.files.some(f=>f.name==='returns.txt'));
}
document.getElementById('file').onchange=async e=>{
  const f=e.target.files[0]; if(!f) return;
  const msg=document.getElementById('upmsg'); msg.className=''; msg.textContent='Reading and indexing '+f.name+'...';
  try{
    const r=await fetch('/upload?name='+encodeURIComponent(f.name),{method:'POST',body:f});
    if(!r.ok){const d=await r.json();throw new Error(d.detail||'Upload failed')}
    renderFiles(await r.json()); msg.textContent='Done. You can ask questions about '+f.name+' now.';
  }catch(err){msg.className='err';msg.textContent=err.message}
  e.target.value='';
};
btn.onclick=ask; q.addEventListener('keydown',e=>{if(e.key==='Enter')ask()});
fetch('/documents').then(r=>r.json()).then(renderFiles);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


if __name__ == "__main__":
    import uvicorn

    OPEN_BROWSER = True
    uvicorn.run(app, host="127.0.0.1", port=8000)
