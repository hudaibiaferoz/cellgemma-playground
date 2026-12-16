"""CellGemma playground (student-friendly GUI).

Run:  python app.py        -> opens http://127.0.0.1:7860
The model runs on Google's public CellGemma Space (Hugging Face). This app only
builds the request, sends it with YOUR token (read from the backend, never shown
on the page), and draws the result. No GPU needed on this computer.

Token: put  HF_TOKEN=hf_...  in a file named .env next to this file (or set the
HF_TOKEN environment variable).
Demo mode (no token, recorded example results): set CELLGEMMA_DEMO=1.
"""
import json
import os
import queue
import re
import threading
import time
import webbrowser

import requests
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

SPACE = "google/cellgemma"
PORT = 7860
DEMO = os.environ.get("CELLGEMMA_DEMO") == "1"


def load_token():
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("HF_TOKEN") and "=" in line:
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return ""


HF_TOKEN = load_token()
app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


@app.get("/api/config")
def config():
    return {"token": bool(HF_TOKEN), "demo": DEMO}


@app.get("/api/smiles")
def smiles(name: str = ""):
    name = name.strip()
    if not name:
        return JSONResponse({"error": "Type a drug name first."}, status_code=400)
    try:
        url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
               f"{requests.utils.quote(name)}/property/IsomericSMILES,CanonicalSMILES,ConnectivitySMILES/JSON")
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        props = r.json()["PropertyTable"]["Properties"][0]
        smi = next((v for k, v in props.items() if "SMILES" in k and isinstance(v, str)), "")
        if not smi:
            return JSONResponse({"error": "PubChem returned no structure for that name."}, status_code=404)
        if len(smi) > 200:
            return JSONResponse({"error": f"That structure is {len(smi)} characters; the model accepts at most 200."}, status_code=400)
        return {"smiles": smi, "cid": props.get("CID")}
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"Lookup failed: {e}"}, status_code=502)


GENE_NOTES = {
    "MYH9": ("Myosin heavy chain 9", "A motor protein that helps the cell change shape and move (part of the cell's muscle-like skeleton)."),
    "HSP90AA1": ("Heat shock protein 90 alpha", "A stress helper that keeps other proteins folded correctly. Often turned up when a cell is under stress."),
    "HSP90AB1": ("Heat shock protein 90 beta", "A stress helper that keeps other proteins folded correctly. Often turned up when a cell is under stress."),
    "NPM1": ("Nucleophosmin", "Helps build ribosomes and keeps the nucleolus (a busy part of the nucleus) organised."),
    "NCL": ("Nucleolin", "Works in the nucleolus on making ribosomes, the cell's protein factories."),
    "EEF2": ("Elongation factor 2", "Moves the ribosome along the message while a protein is being built."),
    "PPP1R15A": ("Protein phosphatase 1 regulatory subunit 15A", "Part of the cell's stress-recovery system; helps restart protein making after stress."),
    "MDM2": ("MDM2", "Keeps the tumour-suppressor p53 in check by tagging it for removal."),
    "SERPINE1": ("PAI-1", "Controls blood clot breakdown and also affects how cells move and stick."),
    "NDRG1": ("N-myc downstream regulated 1", "A stress-responsive gene linked to low oxygen and cell growth control."),
    "CA12": ("Carbonic anhydrase 12", "An enzyme that helps balance acidity (pH) around the cell."),
    "FNDC3B": ("Fibronectin type III domain containing 3B", "Involved in how cells attach to their surroundings and in cell growth signals."),
    "MT-CO1": ("Mitochondrial cytochrome c oxidase I", "Part of the mitochondrial energy chain, where the cell makes most of its ATP."),
    "MT-CO3": ("Mitochondrial cytochrome c oxidase III", "Part of the mitochondrial energy chain, where the cell makes most of its ATP."),
    "MT-ND1": ("Mitochondrial NADH dehydrogenase 1", "Part of the first step of the mitochondrial energy chain."),
    "FTH1": ("Ferritin heavy chain", "Stores iron safely inside the cell."),
    "NF1": ("Neurofibromin 1", "A brake on the RAS growth pathway. Losing it can let cells grow too much."),
    "VCL": ("Vinculin", "Links the cell's skeleton to its attachments to neighbouring cells and surfaces."),
    "ZBTB20": ("Zinc finger and BTB domain 20", "A transcription factor, meaning a protein that switches other genes on or off."),
    "ETNK1": ("Ethanolamine kinase 1", "An enzyme that helps make the fats used to build cell membranes."),
    "USP34": ("Ubiquitin specific peptidase 34", "Helps remove 'delete me' tags from proteins, so it affects how long proteins last."),
    "ARIH1": ("Ariadne RBR E3 ubiquitin ligase 1", "Part of the protein-recycling system: tags proteins for breakdown."),
    "TP53": ("Tumour protein p53", "The 'guardian of the genome': stops damaged cells from dividing or tells them to die."),
    "MYC": ("MYC", "A master switch for growth. Turns on many genes that tell a cell to grow and divide."),
    "KRAS": ("KRAS", "A growth signal switch. Mutated in many cancers."),
    "PTEN": ("PTEN", "A brake on cell growth signals. Often lost in cancers."),
    "DNMT1": ("DNA methyltransferase 1", "Copies DNA 'on/off' tags (methylation) when a cell divides."),
    "EGFR": ("EGFR", "A receptor on the cell surface that receives growth signals."),
}
_gene_cache = {}


def gene_info(sym):
    sym = re.sub(r"[^A-Za-z0-9.\-]", "", sym)[:20].upper()
    if sym in _gene_cache:
        return _gene_cache[sym]
    out = {"symbol": sym, "name": "", "text": ""}
    if sym in GENE_NOTES:
        out["name"], out["text"] = GENE_NOTES[sym]
    else:
        try:
            r = requests.get("https://mygene.info/v3/query",
                             params={"q": f"symbol:{sym}", "species": "human", "fields": "name,summary", "size": 1}, timeout=8)
            hits = r.json().get("hits", [])
            if hits:
                out["name"] = hits[0].get("name", "")
                summ = hits[0].get("summary", "")
                out["text"] = (summ[:260].rsplit(" ", 1)[0] + "...") if len(summ) > 260 else summ
        except Exception:  # noqa: BLE001
            pass
        if not out["text"]:
            if sym.startswith(("RPS", "RPL")):
                out["name"] = out["name"] or "Ribosomal protein"
                out["text"] = "A part of the ribosome, the cell's protein factory."
            elif sym.startswith("MT-"):
                out["name"] = out["name"] or "Mitochondrial gene"
                out["text"] = "A gene carried by the mitochondria, the cell's power plants."
    _gene_cache[sym] = out
    return out


@app.get("/api/gene")
def gene(symbol: str = ""):
    return gene_info(symbol)


def clamp(v, lo, hi, default):
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return default


def clean_request(body):
    kind = "crispr" if body.get("kind") == "crispr" else "drug"
    req = {"dataset": "k562" if kind == "crispr" else "tahoe", "kind": kind,
           "cell_idx": int(clamp(body.get("cell_idx"), 0, 99, 0)),
           "max_new_tokens": int(clamp(body.get("max_new_tokens"), 32, 1024, 180)),
           "temperature": clamp(body.get("temperature"), 0.0, 1.5, 0.0)}
    if kind == "drug":
        req["drug_name"] = str(body.get("drug_name") or "Custom Compound")[:60]
        req["smiles"] = str(body.get("smiles") or "")[:200]
        req["concentration_um"] = clamp(body.get("concentration_um"), 0.001, 100.0, 0.5)
    else:
        req["gene"] = str(body.get("gene") or "").upper()[:20]
    return req


# Recorded results from real runs of the public Space (top genes only). Used in demo mode.
DEMO_SETS = {
    "panobinostat": [("MYH9", 47.5), ("HSP90AA1", 46.7), ("HSP90AB1", 40.8), ("NCL", 38.2), ("EEF2", 36.0),
                     ("FNDC3B", -37.2), ("SERPINE1", -36.2), ("NDRG1", -35.1), ("MDM2", -33.7), ("CA12", -33.6)],
    "imatinib": [("HSP90AB1", 48.4), ("NPM1", 44.8), ("RPS6", 42.7), ("PPP1R15A", 42.6), ("RPS17", 41.9),
                 ("MT-CO3", -32.7), ("ZBTB20", -30.0), ("NF1", -28.6), ("ETNK1", -28.4), ("VCL", -27.5)],
}


def demo_events(req):
    key = "panobinostat" if "panobinostat" in str(req.get("drug_name", "")).lower() else "imatinib"
    genes = DEMO_SETS[key]
    yield {"type": "_status", "message": "demo: recorded example, not a live model call"}
    time.sleep(1.2)
    yield {"seq": 1, "type": "stage1", "note": "demo"}
    time.sleep(1.0)
    toks = [("+" if v > 0 else "-") + g for g, v in genes]
    for i in range(0, len(toks), 2):
        yield {"seq": 2 + i, "type": "stage1", "tokens": toks[: i + 2]}
        time.sleep(0.5)
    yield {"seq": 99, "type": "stage2", "genes": [{"gene": g, "pct": v} for g, v in genes]}


def real_events(req):
    out = queue.Queue()
    DONE = object()

    def worker():
        try:
            from gradio_client import Client
            try:
                client = Client(SPACE, hf_token=HF_TOKEN, verbose=False)
            except TypeError:
                client = Client(SPACE, token=HF_TOKEN, verbose=False)
            job = client.submit(json.dumps(req), api_name="/predict")
            for item in job:
                payload = item[0] if isinstance(item, (list, tuple)) and item else item
                try:
                    out.put(json.loads(payload))
                except (TypeError, json.JSONDecodeError):
                    out.put({"type": "text", "value": str(payload)})
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            hint = ""
            if any(w in msg.lower() for w in ("quota", "limit", "zerogpu")):
                hint = " This looks like the free GPU quota. Wait a while and try again."
            out.put({"type": "_error", "message": msg + hint})
        finally:
            out.put(DONE)

    threading.Thread(target=worker, daemon=True).start()
    yield {"type": "_status", "message": "connecting"}
    while True:
        item = out.get()
        if item is DONE:
            return
        yield item


@app.post("/api/run")
async def run(request: Request):
    body = await request.json()
    req = clean_request(body)
    if req["kind"] == "drug" and not req["smiles"]:
        return JSONResponse({"error": "Enter a drug structure (SMILES), or use Find structure."}, status_code=400)
    if req["kind"] == "crispr" and not req["gene"]:
        return JSONResponse({"error": "Enter a gene name."}, status_code=400)
    if not DEMO and not HF_TOKEN:
        return JSONResponse({"error": "No token found on the server. Put HF_TOKEN=... in the .env file and restart."}, status_code=400)

    def stream():
        yield json.dumps({"type": "_request", "request": req}) + "\n"
        for ev in (demo_events(req) if DEMO else real_events(req)):
            yield json.dumps(ev) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CellGemma playground</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Familjen+Grotesk:wght@500;600;700&family=Source+Sans+3:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--page:#eef2f6;--card:#fff;--ink:#14202b;--mute:#5b6b7b;--line:#d5dde6;--hema:#4b3f9e;--hema-soft:#efecfb;
--eosin:#f7d9e3;--up:#0e8f7e;--down:#cf3a68;--r:16px}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 "Source Sans 3",system-ui,sans-serif}
h1,h2,h3,.disp{font-family:"Familjen Grotesk","Source Sans 3",system-ui,sans-serif}
header{max-width:1300px;margin:0 auto;padding:22px 24px 8px;display:flex;gap:16px;align-items:flex-end;justify-content:space-between;flex-wrap:wrap}
h1{margin:0;font-size:30px;font-weight:700;letter-spacing:-.01em}
.sub{margin:2px 0 0;color:var(--mute);max-width:56ch}
.banner{max-width:1300px;margin:8px auto 0;padding:0 24px}
.banner div{background:#fff7e0;border:1px solid #f0d58a;border-radius:10px;padding:8px 12px;font-size:14px}
main{max-width:1300px;margin:0 auto;padding:12px 24px 40px;display:grid;grid-template-columns:350px 1fr;gap:20px;align-items:start}
@media(max-width:940px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r)}
.bench{padding:18px}
.bench h2{margin:0 0 10px;font-size:17px}
.group{margin-bottom:16px}
.lbl{display:block;font-size:14px;font-weight:600;margin:10px 0 4px}
.hint{font-size:13px;color:var(--mute);margin:2px 0 0}
input[type=text],textarea{width:100%;font:inherit;padding:9px 11px;border:1px solid var(--line);border-radius:10px;background:#fbfcfd;color:var(--ink)}
textarea{resize:vertical;min-height:64px;font-size:13px}
input:focus,textarea:focus,button:focus-visible,summary:focus-visible{outline:3px solid #bdb5f0;outline-offset:1px}
.seg{display:grid;grid-template-columns:1fr 1fr;background:#e8edf3;border-radius:12px;padding:3px;gap:3px}
.seg button{border:0;background:transparent;padding:8px;border-radius:9px;font:600 15px "Familjen Grotesk",sans-serif;color:var(--mute);cursor:pointer}
.seg button[aria-pressed=true]{background:#fff;color:var(--hema);box-shadow:0 1px 3px #0001}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{border:1px solid var(--line);background:#fff;border-radius:999px;padding:4px 11px;font:500 14px "Source Sans 3",sans-serif;cursor:pointer;color:var(--ink)}
.chip:hover{border-color:var(--hema);color:var(--hema)}
.row{display:flex;gap:8px;align-items:center}
.btn{border:1px solid var(--line);background:#fff;border-radius:10px;padding:8px 13px;font:600 14px "Familjen Grotesk",sans-serif;cursor:pointer;color:var(--ink)}
.btn:hover{border-color:var(--hema);color:var(--hema)}
.btn.primary{background:var(--hema);border-color:var(--hema);color:#fff;font-size:16px;padding:11px 22px;border-radius:12px}
.btn.primary:hover{background:#3b3180;color:#fff}
.btn[disabled]{opacity:.5;cursor:not-allowed}
input[type=range]{width:100%;accent-color:var(--hema)}
.val{float:right;font-weight:500;color:var(--hema)}
details{border-top:1px solid var(--line);margin-top:10px;padding-top:8px}
summary{cursor:pointer;font-weight:600;font-size:14px}
.stage{padding:14px 16px 12px}
#sim{width:100%;height:auto;display:block}
.steps{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 6px}
.st{font-size:13px;padding:3px 10px;border-radius:999px;background:#eef1f5;color:#7a8896}
.st.now{background:var(--hema);color:#fff}.st.done{background:#dff3ee;color:#0b6e61}
.stage{position:relative}
.pill{position:absolute;top:12px;right:14px;font-size:13px;font-weight:600;padding:4px 12px;border-radius:999px;background:#fff7e0;border:1px solid #f0d58a;color:#8a6410}
.pill.ok{background:#dff3ee;border-color:#a5dccf;color:#0b6e61}
.sk i{display:block;height:12px;border-radius:6px;background:linear-gradient(90deg,#eef1f5 25%,#e1e7ee 50%,#eef1f5 75%);background-size:200% 100%;animation:shim 1.3s linear infinite;margin:14px 0}
@keyframes shim{to{background-position:-200% 0}}
.nd{fill:#9a90ea}svg.running .nd{animation:pulse 1s ease-in-out infinite}
.ask{max-width:1252px;margin:8px auto 4px;padding:14px 18px}
@media(max-width:1300px){.ask{margin-left:24px;margin-right:24px}}
.ask input[type=text]{font-size:16px;padding:11px 13px}
.gn{cursor:help;border-bottom:1px dotted #9aa8b6}
.gn:hover,.gn:focus-visible{color:var(--hema)}
#gtip{position:fixed;z-index:50;max-width:320px;background:#14202b;color:#fff;border-radius:12px;padding:10px 13px;font-size:14px;line-height:1.4;box-shadow:0 8px 24px #0004;pointer-events:none;display:none}
#gtip b{font-family:"Familjen Grotesk",sans-serif;font-size:16px}
#gtip .nm{color:#c9c3f5;font-size:13px}
#gtip .ch{margin-top:6px;padding-top:6px;border-top:1px solid #ffffff30;font-size:13px}
.explain{margin:6px 0 0;font-size:15px;color:#33415a;min-height:23px}
#bars line{stroke-dasharray:var(--l);animation:grow .7s ease-out both}
#bars text{animation:fadein .5s .5s both}
@keyframes grow{from{stroke-dashoffset:var(--l)}to{stroke-dashoffset:0}}
@keyframes fadein{from{opacity:0}to{opacity:1}}
.tok{display:flex;flex-wrap:wrap;gap:4px;min-height:24px}
.tok span{font-size:12px;padding:2px 8px;border-radius:999px}
.tok .u{background:#dff3ee;color:#0b6e61}.tok .d{background:#fbe3ea;color:#a52a4f}
.results{margin-top:18px;padding:16px 18px}
.results h2{margin:0;font-size:19px}
.rhead{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media(max-width:700px){.cols{grid-template-columns:1fr}}
.cols h3{margin:6px 0;font-size:15px}
.g{display:grid;grid-template-columns:96px 1fr 64px;gap:8px;align-items:center;padding:4px 0;border-bottom:1px solid #eef1f5;font-size:15px}
.g b{font-weight:600}.g .bar{height:8px;background:#eef1f5;border-radius:4px;overflow:hidden}.g .bar i{display:block;height:100%}
.g .n{text-align:right;font-variant-numeric:tabular-nums}
.up i{background:var(--up)}.down i{background:var(--down)}
.empty{color:var(--mute);padding:20px 0}
.err{color:#a52a4f;background:#fdecf1;border:1px solid #f5bccc;border-radius:10px;padding:10px 12px;margin:8px 0}
dialog{border:1px solid var(--line);border-radius:var(--r);max-width:860px;width:92vw;padding:0}
dialog::backdrop{background:#0b132055}
.mh{display:flex;justify-content:space-between;align-items:center;padding:14px 18px;border-bottom:1px solid var(--line)}
.mh h2{margin:0;font-size:18px}
pre{margin:0;padding:16px 18px;white-space:pre-wrap;word-break:break-word;font:13px/1.5 ui-monospace,Consolas,monospace;max-height:60vh;overflow:auto}
@keyframes spin{to{transform:rotate(360deg)}}
.orbit{transform-box:fill-box;transform-origin:center;animation:spin 14s linear infinite}
svg.running .orbit{animation-duration:3.5s}
@keyframes pulse{50%{opacity:.45}}
svg.running .lens{animation:pulse 1.1s ease-in-out infinite}
.flow{display:none}svg.running .flow{display:inline}
@media(prefers-reduced-motion:reduce){.sk i,.nd,.orbit,.lens,#bars line,#bars text{animation:none!important}}
</style></head><body>
<header>
  <div><h1>CellGemma playground</h1>
  <p class="sub">Choose a drug or switch off a gene, run the model, and see which genes a cell is predicted to turn up or down.</p></div>
  <div class="row"><button class="btn" id="promptBtn" disabled>Show prompt</button><button class="btn primary" id="runBtn">Run prediction</button></div>
</header>
<div class="banner" id="banner"></div>
<section class="ask card" aria-label="Ask in plain English">
  <label for="askIn" class="disp" style="font-weight:600;font-size:17px">Describe your experiment</label>
  <div class="row" style="margin-top:6px"><input type="text" id="askIn" placeholder="For example: What happens to a lung cell treated with imatinib at 2 µM?" autocomplete="off"><button class="btn primary" id="askBtn" style="white-space:nowrap">Ask and run</button></div>
  <div class="chips" style="margin-top:8px" id="askEx"></div>
  <p class="hint" id="askUnd" aria-live="polite" style="margin-top:8px">Type a sentence naming a drug or a gene. The app picks out the drug, dose, gene and cell number, fills in the form on the left and runs it.</p>
</section>
<main>
<aside class="card bench" aria-label="Experiment settings">
  <h2>Set up your experiment</h2>
  <div class="group"><span class="lbl" style="margin-top:0">Quick examples</span>
    <div class="chips" id="chips"></div></div>
  <div class="seg" role="group" aria-label="Type of change">
    <button id="tabDrug" aria-pressed="true">Drug</button><button id="tabGene" aria-pressed="false">Gene knockdown</button></div>
  <div id="drugBox">
    <label class="lbl" for="drugName">Drug name</label><input type="text" id="drugName" value="Imatinib" maxlength="60">
    <label class="lbl" for="smiles">Drug structure (SMILES)</label>
    <textarea id="smiles" maxlength="200">CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5</textarea>
    <div class="row" style="margin-top:6px"><button class="btn" id="findBtn">Find structure from name</button></div>
    <p class="hint" id="findMsg">SMILES is a text code for a molecule's shape.</p>
    <label class="lbl" for="conc">Dose <span class="val" id="concV"></span></label>
    <input type="range" id="conc" min="0" max="100" value="54">
    <p class="hint">In micromolar (µM), from 0.001 to 100.</p>
  </div>
  <div id="geneBox" hidden>
    <label class="lbl" for="gene">Gene to switch off</label><input type="text" id="gene" value="MYC" maxlength="20" list="genes" autocomplete="off">
    <datalist id="genes"><option>MYC<option>DNMT1<option>TP53<option>KRAS<option>EGFR<option>PTEN<option>BCL2<option>CDK4<option>STAT3<option>BRCA1</datalist>
    <p class="hint">Type any human gene symbol. A CRISPR knockdown lowers the gene's activity.</p>
  </div>
  <div class="group" style="margin-top:14px">
    <label class="lbl" for="cell">Starting cell <span class="val" id="cellV"></span></label>
    <input type="range" id="cell" min="0" max="99" value="0">
    <label class="lbl" for="temp">Randomness <span class="val" id="tempV"></span></label>
    <input type="range" id="temp" min="0" max="15" value="0">
    <p class="hint">0 gives the same answer every time.</p>
  </div>
  <details><summary>Advanced: edit the request yourself</summary>
    <label class="lbl" for="maxTok">Longest answer <span class="val" id="tokV"></span></label>
    <input type="range" id="maxTok" min="32" max="1024" value="180" step="1">
    <label class="lbl" for="json">Request sent to the model</label>
    <textarea id="json" rows="9" spellcheck="false"></textarea>
    <label class="row" style="margin-top:6px"><input type="checkbox" id="useJson"> Send my edited request instead</label>
  </details>
</aside>
<section>
  <div class="card stage"><span class="pill" id="gpuPill" hidden></span>
    <svg id="sim" viewBox="0 0 1040 380" role="img" aria-label="A cell and a change go into CellGemma, which predicts a new cell">
      <defs>
        <radialGradient id="lensG"><stop offset="0" stop-color="#9a90ea"/><stop offset="1" stop-color="#4b3f9e"/></radialGradient>
        <radialGradient id="cellG"><stop offset="0" stop-color="#fdeef3"/><stop offset="1" stop-color="#f7d9e3"/></radialGradient>
        <radialGradient id="predG"><stop offset="0" stop-color="#eafaf6"/><stop offset="1" stop-color="#cdeee7"/></radialGradient>
        <radialGradient id="boxG" cx=".5" cy=".3" r=".9"><stop offset="0" stop-color="#f7f5ff"/><stop offset="1" stop-color="#e9e5fb"/></radialGradient>
      </defs>
      <!-- drug / gene badge -->
      <g><circle cx="62" cy="62" r="34" fill="#fff" stroke="#4b3f9e" stroke-width="2.5"/><g id="badge"></g></g>
      <text id="badgeT" x="106" y="66" text-anchor="start" font-size="12" font-weight="600" fill="#4b3f9e">Custom molecule</text>
      <path d="M 84 90 Q 100 112 108 134" fill="none" stroke="#9a90ea" stroke-width="2" stroke-dasharray="4 5"/>
      <!-- starting cell -->
      <g id="cell0"></g>
      <g class="orbit"><ellipse cx="120" cy="188" rx="96" ry="90" fill="none" stroke="#c9d3de" stroke-dasharray="3 6"/><g id="orbItem"></g></g>
      <text id="lcap1" x="120" y="346" text-anchor="middle" font-size="15" font-weight="700" fill="#14202b"></text>
      <text id="lcap2" x="120" y="365" text-anchor="middle" font-size="13" font-weight="600" fill="#b8791a"></text>
      <!-- arrow cell -> model -->
      <line x1="226" y1="188" x2="284" y2="188" stroke="#9a90ea" stroke-width="3" stroke-linecap="round"/>
      <path d="M 276 181 L 287 188 L 276 195" fill="none" stroke="#9a90ea" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- channels -->
      <path id="pUp" d="M 566 150 C 640 150 660 176 738 184" fill="none" stroke="#0e8f7e" stroke-width="2.5" opacity=".55"/>
      <path id="pDn" d="M 566 226 C 640 226 660 200 738 192" fill="none" stroke="#cf3a68" stroke-width="2.5" opacity=".55"/>
      <g class="flow">
        <circle r="4.5" fill="#0e8f7e"><animateMotion dur="1.5s" repeatCount="indefinite"><mpath href="#pUp"/></animateMotion></circle>
        <circle r="4.5" fill="#0e8f7e"><animateMotion dur="1.5s" begin="0.5s" repeatCount="indefinite"><mpath href="#pUp"/></animateMotion></circle>
        <circle r="4.5" fill="#0e8f7e"><animateMotion dur="1.5s" begin="1s" repeatCount="indefinite"><mpath href="#pUp"/></animateMotion></circle>
        <circle r="4.5" fill="#cf3a68"><animateMotion dur="1.5s" begin=".25s" repeatCount="indefinite"><mpath href="#pDn"/></animateMotion></circle>
        <circle r="4.5" fill="#cf3a68"><animateMotion dur="1.5s" begin=".75s" repeatCount="indefinite"><mpath href="#pDn"/></animateMotion></circle>
        <circle r="4.5" fill="#cf3a68"><animateMotion dur="1.5s" begin="1.25s" repeatCount="indefinite"><mpath href="#pDn"/></animateMotion></circle>
        <circle r="4.5" fill="#4b3f9e"><animateMotion dur="1s" repeatCount="indefinite" path="M 226 188 L 284 188"/></circle>
        <circle r="4.5" fill="#4b3f9e"><animateMotion dur="1s" begin=".5s" repeatCount="indefinite" path="M 226 188 L 284 188"/></circle>
      </g>
      <!-- model -->
      <rect x="290" y="62" width="268" height="252" rx="22" fill="url(#boxG)" stroke="#cfc8f2" stroke-width="2"/>
      <text x="384" y="96" text-anchor="middle" font-size="21" font-weight="700" fill="#4b3f9e" font-family="Familjen Grotesk, sans-serif">CellGemma</text>
      <rect x="470" y="80" width="40" height="20" rx="10" fill="#fff" stroke="#cfc8f2"/><text x="490" y="94" text-anchor="middle" font-size="11" font-weight="700" fill="#6a60b5">E4B</text>
      <rect x="306" y="112" width="160" height="136" rx="14" fill="#fff" stroke="#ddd8f6"/>
      <g id="net"></g>
      <circle class="lens" cx="386" cy="180" r="15" fill="url(#lensG)"/><circle cx="386" cy="180" r="5" fill="#fff" opacity=".8"/>
      <rect x="476" y="112" width="68" height="136" rx="14" fill="#fff" stroke="#ddd8f6"/>
      <text x="510" y="132" text-anchor="middle" font-size="13" fill="#0e8f7e">&#8963;</text>
      <text transform="translate(516 180) rotate(90)" text-anchor="middle" font-size="12" font-weight="700" fill="#6a60b5" letter-spacing="2">DECODER</text>
      <text x="510" y="238" text-anchor="middle" font-size="13" fill="#cf3a68">&#8964;</text>
      <circle id="sdot" cx="322" cy="276" r="5" fill="#9aa8b6"/>
      <text id="mline" x="334" y="281" font-size="14" font-weight="600" fill="#33415a">Ready</text>
      <text id="mtok" x="424" y="302" text-anchor="middle" font-size="12" font-weight="600" fill="#6a60b5"></text>
      <circle cx="566" cy="150" r="13" fill="#dff3ee" stroke="#0e8f7e" stroke-width="1.5"/><text x="566" y="156" text-anchor="middle" font-size="18" font-weight="700" fill="#0b6e61">+</text>
      <circle cx="566" cy="226" r="13" fill="#fbe3ea" stroke="#cf3a68" stroke-width="1.5"/><text x="566" y="231" text-anchor="middle" font-size="18" font-weight="700" fill="#a52a4f">&#8722;</text>
      <text x="424" y="346" text-anchor="middle" font-size="15" font-weight="700" fill="#14202b">Gemma 4 E4B + residual decoder</text>
      <text x="424" y="365" text-anchor="middle" font-size="13" fill="#5b6b7b">Single-cell perturbation model</text>
      <!-- predicted cell -->
      <g id="pred" opacity=".45"></g>
      <g id="bars"></g>
      <text x="790" y="346" text-anchor="middle" font-size="15" font-weight="700" fill="#14202b">Predicted single cell</text>
      <text id="pcap" x="790" y="365" text-anchor="middle" font-size="13" fill="#5b6b7b">Awaiting simulation</text>
    </svg>
    <div class="steps" id="steps"></div>
    <p class="explain" id="explain"></p>
    <div class="row" style="margin-top:6px"><button class="btn" id="replayBtn" hidden>Replay the animation</button></div>
    <div class="tok" id="tok" aria-live="polite"></div>
  </div>
  <div class="card results" id="results">
    <div class="rhead"><div><h2 id="rtitle">Predicted gene changes</h2><p class="hint" id="rsub" style="margin:0"></p></div>
      <div class="row"><button class="btn" id="csvBtn" disabled>Download table</button><button class="btn" id="rawBtn" disabled>Raw output</button></div></div>
    <div id="rbody"><p class="empty">Pick a drug or gene on the left and press Run prediction. Results appear here.</p></div>
  </div>
</section>
</main>
<div id="gtip" role="tooltip"></div>
<dialog id="dlg"><div class="mh"><h2 id="dlgT">Prompt</h2><div class="row"><button class="btn" id="copyBtn">Copy</button><button class="btn" id="closeBtn">Close</button></div></div><pre id="dlgBody"></pre></dialog>
<script>
const $=id=>document.getElementById(id);
const STEPS=["Waiting for GPU","Encoding the cell","Writing gene tokens","Decoding expression","Done"];
const CHIPS={drugs:[["Panobinostat","Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"],["Imatinib","CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5"],["Dasatinib",null],["Trametinib",null]],
 genes:["MYC","DNMT1","TP53","KRAS","PTEN"]};
let mode="drug",events=[],running=false,rows=null,lastPrompt="",lastReq=null,timer=null,t0=0;
const concVal=()=>Number(Math.pow(10,(+$("conc").value/100)*5-3).toPrecision(2));
function fmtConc(){const c=concVal();return c<1?c.toFixed(2):c<10?c.toFixed(1):String(Math.round(c))}
function readReq(){
  const r={kind:mode==="drug"?"drug":"crispr",cell_idx:+$("cell").value,temperature:+$("temp").value/10,max_new_tokens:+$("maxTok").value};
  if(mode==="drug"){r.drug_name=$("drugName").value.trim()||"Custom Compound";r.smiles=$("smiles").value.trim();r.concentration_um=concVal()}
  else r.gene=$("gene").value.trim().toUpperCase();
  return r}
function syncUI(){
  $("concV").textContent=fmtConc()+" µM";$("cellV").textContent="cell "+$("cell").value;$("tempV").textContent=(+$("temp").value/10).toFixed(1);$("tokV").textContent=$("maxTok").value;
  if(!$("useJson").checked)$("json").value=JSON.stringify(readReq(),null,2);
  if(!running&&!rows)setCaps();}
function setCaps(){
  const r=readReq(),ds=mode==="drug"?"A549":"K562";
  $("lcap1").textContent="Untreated "+ds+" cell #"+r.cell_idx;
  $("lcap2").textContent=mode==="drug"?"+ "+(r.drug_name||"drug")+" ("+fmtConc()+" µM)":(r.gene||"gene")+" switched off";
  $("rsub").textContent=(mode==="drug"?"A549 lung carcinoma":"K562 leukemia")+" · single cell #"+r.cell_idx}
function setMode(m){mode=m;setOrb();$("tabDrug").setAttribute("aria-pressed",m==="drug");$("tabGene").setAttribute("aria-pressed",m==="gene");
  $("drugBox").hidden=m!=="drug";$("geneBox").hidden=m!=="gene";syncUI();setCaps()}
$("tabDrug").onclick=()=>setMode("drug");$("tabGene").onclick=()=>setMode("gene");
document.querySelectorAll("input,textarea").forEach(e=>e.addEventListener("input",()=>{if(e.id!=="json"){syncUI();setCaps()}}));
$("json").addEventListener("input",()=>{});
// chips
(function(){const c=$("chips");
  CHIPS.drugs.forEach(([n,s])=>{const b=document.createElement("button");b.className="chip";b.textContent=n;b.onclick=async()=>{setMode("drug");$("drugName").value=n;
     if(s){$("smiles").value=s;$("findMsg").textContent="Structure loaded."}else await find();syncUI();setCaps()};c.appendChild(b)});
  CHIPS.genes.forEach(g=>{const b=document.createElement("button");b.className="chip";b.textContent="Switch off "+g;b.onclick=()=>{setMode("gene");$("gene").value=g;syncUI();setCaps()};c.appendChild(b)})})();
async function find(){
  const n=$("drugName").value.trim();$("findMsg").textContent="Looking up "+n+"...";
  try{const r=await fetch("/api/smiles?name="+encodeURIComponent(n));const j=await r.json();
    if(!r.ok)throw new Error(j.error||"Lookup failed");$("smiles").value=j.smiles;$("findMsg").textContent="Structure found for "+n+".";}
  catch(e){$("findMsg").textContent=e.message}}
$("findBtn").onclick=async()=>{await find();syncUI()};
// ---------- parsing the streamed events (best effort) ----------
function walk(o,f,k){f(k,o);if(Array.isArray(o))o.forEach(v=>walk(v,f,k));else if(o&&typeof o==="object")Object.entries(o).forEach(([kk,v])=>walk(v,f,kk))}
function findPrompt(){let best="";events.forEach(e=>walk(e,(k,v)=>{if(typeof v==="string"&&/prompt/i.test(k||"")&&v.length>best.length)best=v}));return best}
function liveTokens(){if(!events.length)return[];const t=JSON.stringify(events);const seen=new Set(),out=[];
  for(const m of t.matchAll(/(?<![\w.])([+-][A-Z][A-Z0-9][A-Z0-9\-.]{0,13})(?![\w])/g)){if(!seen.has(m[1])){seen.add(m[1]);out.push(m[1])}}return out}
function findRows(){let best=null;events.forEach(e=>walk(e,(k,v)=>{
  if(Array.isArray(v)&&v.length&&v.every(x=>x&&typeof x==="object"&&!Array.isArray(x))){
    const keys=Object.keys(v[0]);if(keys.some(x=>/gene|symbol/i.test(x))&&(!best||v.length>best.length))best=v}}));
  if(!best)return null;
  const gk=Object.keys(best[0]).find(x=>/gene|symbol/i.test(x));
  const nums=Object.keys(best[0]).filter(x=>typeof best[0][x]==="number");
  const vk=nums.find(x=>/pct|percent|shift|lfc|log|delta|fold/i.test(x))||nums[0];
  return best.map(r=>({gene:String(r[gk]),value:vk?+r[vk]:null}))}
function split(){let rs=findRows();
  if(!rs){const t=liveTokens();if(!t.length)return null;rs=t.map(x=>({gene:x.slice(1),value:null,sign:x[0]==="+"?1:-1}))}
  const sgn=r=>r.value==null?r.sign:Math.sign(r.value);
  const up=rs.filter(r=>sgn(r)>0).sort((a,b)=>(b.value??0)-(a.value??0)),dn=rs.filter(r=>sgn(r)<0).sort((a,b)=>(a.value??0)-(b.value??0));
  return{all:rs,up,dn}}
// ---------- drawing ----------
function step(state,sp){if(state==="done")return 4;if(!events.length)return 0;if(sp&&sp.all.some(r=>r.value!=null))return 3;if(liveTokens().length)return 2;return 1}
function drawSteps(state,sp){const cur=state==="idle"?-1:step(state,sp);
  $("steps").innerHTML=state==="idle"?"":STEPS.map((s,i)=>`<span class="st ${state==="done"||i<cur?"done":i===cur?"now":""}">${s}</span>`).join("")}
function drawBars(sp){const g=$("bars");if(!sp){g.innerHTML="";return}
  const vals=[...sp.up.slice(0,4),...sp.dn.slice(0,4)].map(r=>Math.abs(r.value??1)),mx=Math.max(...vals,1e-9);
  const cx=790,cy=188,r0=62;
  const rad=(items,a0,a1,col)=>items.map((it,i)=>{const n=items.length,ang=(n>1?a0+(a1-a0)*i/(n-1):(a0+a1)/2)*Math.PI/180;
    const ln=8+((it.value==null?.6:Math.abs(it.value)/mx))*46,x1=cx+r0*Math.cos(ang),y1=cy+r0*Math.sin(ang),x2=cx+(r0+ln)*Math.cos(ang),y2=cy+(r0+ln)*Math.sin(ang);
    const tx=cx+(r0+ln+7)*Math.cos(ang),ty=cy+(r0+ln+7)*Math.sin(ang)+4,lab=it.gene+(it.value==null?"":isLog()?" "+(it.value>0?"+":"")+pctOf(it.value).toFixed(0)+"%":" "+(it.value>0?"+":"")+fmt(it.value));
    const tip=it.gene+": "+(col==="#0e8f7e"?"predicted to turn up":"predicted to turn down")+(it.value==null?"":isLog()?" by about "+Math.abs(pctOf(it.value)).toFixed(0)+"% (log-change "+it.value.toFixed(2)+")":" by about "+Math.abs(it.value).toFixed(1)+"%");
    return `<g data-gene="${it.gene}" data-tip="${tip}" style="cursor:help"><line style="--l:${ln.toFixed(1)}" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${col}" stroke-width="7" stroke-linecap="round"/><text x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" font-size="12" font-weight="600" fill="${col}">${lab}</text></g>`}).join("");
  g.innerHTML=rad(sp.up.slice(0,4),-76,-16,"#0e8f7e")+rad(sp.dn.slice(0,4),16,76,"#cf3a68")}
const isLog=()=>rows&&rows.every(r=>r.value==null||Math.abs(r.value)<3);
const pctOf=v=>(Math.exp(v)-1)*100;
const fmt=v=>Math.abs(v)>=10?v.toFixed(1):v.toFixed(2);
const EXPLAIN=["Press Run prediction. The cell and your change are sent to CellGemma.",
 "Your request is queued for a shared GPU. This is the slow part when many people are using it.",
 "The model reads the cell's most active genes as text, together with your drug or gene change.",
 "CellGemma now writes a ranked list of genes, + for turned up and - for turned down, one token at a time.",
 "A second small network turns that ranked list into expression numbers for the predicted cell.",
 "Done. Bar length shows how large each predicted change is. Hover a bar for details."];
function cellShape(cx,cy,r,seed){let p=[];for(let i=0;i<72;i++){const t=i/72*2*Math.PI,k=1+.045*Math.sin(3*t+seed)+.03*Math.sin(5*t+seed*2);p.push([cx+r*k*Math.cos(t),cy+r*k*Math.sin(t)])}
  return "M"+p.map(q=>q[0].toFixed(1)+" "+q[1].toFixed(1)).join(" L")+" Z"}
function mkCell(cx,cy,r,o){let h=`<path d="${cellShape(cx,cy,r,o.seed)}" fill="url(#${o.grad})" stroke="${o.stroke}" stroke-width="3.5"/>`;
  for(let i=0;i<24;i++){const t=i/24*2*Math.PI,k=1+.045*Math.sin(3*t+o.seed)+.03*Math.sin(5*t+o.seed*2),x=cx+r*k*Math.cos(t),y=cy+r*k*Math.sin(t),x2=cx+(r*k+7)*Math.cos(t),y2=cy+(r*k+7)*Math.sin(t);
    h+=`<line x1="${x.toFixed(1)}" y1="${y.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${o.stroke}" stroke-width="1.6" opacity=".7"/>`}
  h+=`<circle cx="${cx}" cy="${cy}" r="${r*.42}" fill="${o.nuc}" opacity=".9"/><circle cx="${cx}" cy="${cy}" r="${r*.5}" fill="none" stroke="${o.stroke}" stroke-dasharray="3 4" opacity=".8"/>`;
  h+=`<path d="M${cx-r*.18} ${cy-r*.05} q${r*.1} -${r*.2} ${r*.18} 0 t${r*.18} 0" fill="none" stroke="#fff" stroke-width="2.2" opacity=".8"/>`;
  [[-.62,-.3],[.58,-.42],[-.5,.55],[.55,.5],[.05,-.72],[-.1,.74],[.75,.05]].forEach(([dx,dy],i)=>{h+=`<circle cx="${cx+dx*r}" cy="${cy+dy*r}" r="${3+(i%3)}" fill="#fff" stroke="${o.stroke}" stroke-width="1.2" opacity=".95"/>`});
  return h}
function buildNet(){const L=[[3,"x"],[5],[5],[3]],X=[326,360,394,428,452].slice(0,4),Y0=122,H=116;let nodes=[],h="";
  const xs=[322,358,394,430];L.forEach((l,i)=>{const n=l[0];nodes.push([...Array(n)].map((_,j)=>[xs[i],Y0+10+(H-20)*(n===1?.5:j/(n-1))]))});
  for(let i=0;i<3;i++)nodes[i].forEach(a=>nodes[i+1].forEach(b=>{h+=`<line x1="${a[0]}" y1="${a[1].toFixed(0)}" x2="${b[0]}" y2="${b[1].toFixed(0)}" stroke="#d9d4f5" stroke-width="1"/>`}));
  nodes.flat().forEach((q,i)=>{h+=`<circle class="nd" cx="${q[0]}" cy="${q[1].toFixed(0)}" r="4.5" style="animation-delay:${(i*97)%900}ms"/>`});
  $("net").innerHTML=h}
function setOrb(){
  const o=$("orbItem"),b=$("badge");
  if(mode==="drug"){
    o.innerHTML='<g transform="translate(216 188)"><polygon points="0,-12 10.4,-6 10.4,6 0,12 -10.4,6 -10.4,-6" fill="#14202b"/><circle r="4" fill="#fff"/></g>';
    b.innerHTML='<g transform="translate(62 62)"><g stroke="#8d86c8" stroke-width="3" stroke-linecap="round"><line x1="-16" y1="8" x2="-4" y2="-6"/><line x1="-4" y1="-6" x2="10" y2="-12"/><line x1="-4" y1="-6" x2="2" y2="10"/><line x1="2" y1="10" x2="16" y2="8"/></g><circle cx="-16" cy="8" r="6" fill="#4b3f9e"/><circle cx="-4" cy="-6" r="7" fill="#14202b"/><circle cx="10" cy="-12" r="5" fill="#cf3a68"/><circle cx="2" cy="10" r="6" fill="#0e8f7e"/><circle cx="16" cy="8" r="5" fill="#9a90ea"/></g>';
    $("badgeT").textContent="Custom molecule"}
  else{
    o.innerHTML='<g transform="translate(216 188)"><line x1="-9" y1="-9" x2="9" y2="9" stroke="#cf3a68" stroke-width="5" stroke-linecap="round"/><line x1="9" y1="-9" x2="-9" y2="9" stroke="#cf3a68" stroke-width="5" stroke-linecap="round"/></g>';
    b.innerHTML='<g transform="translate(62 62)" fill="none" stroke-linecap="round"><path d="M-12 -22 C 14 -12 -14 -2 12 8 S -8 18 -12 22" stroke="#4b3f9e" stroke-width="3.5"/><path d="M12 -22 C -14 -12 14 -2 -12 8 S 8 18 12 22" stroke="#9a90ea" stroke-width="3.5"/><line x1="-14" y1="-10" x2="14" y2="-10" stroke="#cf3a68" stroke-width="3.5" opacity="0"/></g><line x1="48" y1="48" x2="76" y2="76" stroke="#cf3a68" stroke-width="4"/><line x1="76" y1="48" x2="48" y2="76" stroke="#cf3a68" stroke-width="4"/>';
    $("badgeT").textContent="Gene switched off"}
  $("cell0").innerHTML=mkCell(120,188,66,{seed:1.3,grad:"cellG",stroke:mode==="drug"?"#b0568a":"#7b6ed0",nuc:"#8f84e6"});
  $("pred").innerHTML=`<circle cx="790" cy="188" r="104" fill="none" stroke="#cfe6e1" stroke-dasharray="2 6"/><circle cx="790" cy="188" r="82" fill="none" stroke="#bfe0d9" stroke-dasharray="4 6"/>`+mkCell(790,188,58,{seed:2.1,grad:"predG",stroke:"#0e8f7e",nuc:"#37b3a1"})+`<rect x="764" y="172" width="52" height="16" rx="8" fill="#fff" stroke="#0e8f7e" opacity=".9"/><text x="790" y="184" text-anchor="middle" font-size="10" font-weight="700" fill="#0b6e61">baseline</text>`}
function skel(){return `<div class="cols sk"><div><i style="width:90%"></i><i style="width:75%"></i><i style="width:85%"></i><i style="width:70%"></i><i style="width:80%"></i></div><div><i style="width:80%"></i><i style="width:88%"></i><i style="width:72%"></i><i style="width:84%"></i><i style="width:76%"></i></div></div>`}
function paint(state,line,sp){
  const idx=state==="idle"?(rows?5:0):state==="done"?5:step(state,sp)+1;
  $("explain").textContent=EXPLAIN[Math.min(idx,5)];
  const tk=state==="running"?liveTokens().slice(-3).join("  "):"";$("mtok").textContent=tk;
  $("replayBtn").hidden=!(state==="done"&&sp);const svg=$("sim");svg.classList.toggle("running",state==="running");
  $("mline").textContent=line;$("pred").setAttribute("opacity",state==="done"?"1":".4");
  $("pcap").textContent=state==="done"?"bar length shows the size of the change":state==="running"?"Simulating...":"Awaiting simulation";
  const gp=$("gpuPill");gp.hidden=state==="idle";gp.className="pill"+(events.length||state==="done"?" ok":"");gp.textContent=state==="done"?"Complete":events.length?"GPU acquired":"Waiting for a GPU...";
  $("sdot").setAttribute("fill",state==="running"?(events.length?"#0e8f7e":"#e0a21b"):state==="done"?"#0e8f7e":"#9aa8b6");
  $("rtitle").textContent=state==="running"?(events.length?"Predicting gene changes...":"Acquiring GPU and encoding single cell..."):"Predicted gene changes";
  drawBars(state==="done"?sp:null);drawSteps(state,sp);
  const t=state==="running"?liveTokens().slice(-18):[];
  $("tok").innerHTML=t.map(x=>`<span class="${x[0]==="+"?"u":"d"}">${x}</span>`).join("")}
function chg(r,up){return r.value==null?(up?"Predicted to turn up":"Predicted to turn down"):(up?"Predicted to turn up":"Predicted to turn down")+(isLog()?" by about "+Math.abs(pctOf(r.value)).toFixed(0)+"%":" ("+fmt(r.value)+")")}
const GCACHE={};let gtok=0;
async function geneInfo(g){if(GCACHE[g])return GCACHE[g];try{const r=await fetch("/api/gene?symbol="+encodeURIComponent(g));GCACHE[g]=await r.json()}catch{GCACHE[g]={name:"",text:""}}return GCACHE[g]}
function placeTip(x,y){const t=$("gtip");t.style.display="block";const w=t.offsetWidth,h=t.offsetHeight;
  t.style.left=Math.max(8,Math.min(innerWidth-w-8,x+14))+"px";t.style.top=Math.max(8,Math.min(innerHeight-h-8,y+16))+"px"}
async function showTip(el,x,y){const g=el.dataset.gene,my=++gtok,t=$("gtip");
  const head=`<b>${g}</b>`;t.innerHTML=head+`<div class="nm">Looking up...</div><div class="ch">${el.dataset.tip||""}</div>`;placeTip(x,y);
  const d=await geneInfo(g);if(my!==gtok)return;
  t.innerHTML=head+(d.name?`<div class="nm">${d.name}</div>`:"")+`<div>${d.text||"No short description found. Search the gene symbol on genecards.org or ncbi.nlm.nih.gov/gene."}</div><div class="ch">${el.dataset.tip||""}</div>`;placeTip(x,y)}
document.addEventListener("mouseover",e=>{const el=e.target.closest("[data-gene]");if(el)showTip(el,e.clientX,e.clientY)});
document.addEventListener("mousemove",e=>{if($("gtip").style.display==="block"&&e.target.closest("[data-gene]"))placeTip(e.clientX,e.clientY)});
document.addEventListener("mouseout",e=>{if(e.target.closest("[data-gene]")){gtok++;$("gtip").style.display="none"}});
document.addEventListener("focusin",e=>{const el=e.target.closest&&e.target.closest("[data-gene]");if(el){const b=el.getBoundingClientRect();showTip(el,b.left,b.bottom)}});
document.addEventListener("focusout",()=>{gtok++;$("gtip").style.display="none"});
function list(items,cls){if(!items.length)return `<p class="empty">None found.</p>`;
  const mx=Math.max(...items.map(r=>Math.abs(r.value??1)),1e-9);
  return items.slice(0,10).map(r=>`<div class="g ${cls}"><b class="gn" tabindex="0" data-gene="${r.gene}" data-tip="${chg(r,cls==="up")}">${r.gene}</b><span class="bar"><i style="width:${Math.max(6,(r.value==null?.6:Math.abs(r.value)/mx)*100)}%"></i></span><span class="n">${r.value==null?"":isLog()?(pctOf(r.value)>0?"+":"")+pctOf(r.value).toFixed(0)+"%":(r.value>0?"+":"")+fmt(r.value)}</span></div>`).join("")}
function showResults(sp,err){
  if(err){$("rbody").innerHTML=`<div class="err">${err}</div>`;return}
  if(!sp){$("rbody").innerHTML=`<p class="empty">The run finished but no gene table could be read. Open Raw output to see what came back.</p>`;return}
  $("rbody").innerHTML=`<div class="cols"><div><h3>Turned up (${sp.up.length})</h3>${list(sp.up,"up")}</div><div><h3>Turned down (${sp.dn.length})</h3>${list(sp.dn,"down")}</div></div>
   <p class="hint" style="margin-top:10px">Showing the top 10 each. Hover or tab to a gene name to see what it does. Each number is the predicted change in that gene's activity compared with the untreated cell. These are predictions for lab-grown cells, not lab results and not advice for any patient. The dose is the concentration in a dish, not a patient dose.</p>`}
// ---------- run ----------
async function run(){
  if(running)return;
  let req;try{req=$("useJson").checked?JSON.parse($("json").value):readReq()}catch(e){showResults(null,"The request JSON is not valid: "+e.message);return}
  events=[];rows=null;lastReq=req;running=true;$("runBtn").disabled=true;$("promptBtn").disabled=true;$("csvBtn").disabled=true;$("rawBtn").disabled=true;
  $("rbody").innerHTML=skel();
  t0=Date.now();paint("running","Waiting for a GPU...",null);
  timer=setInterval(()=>{const s=Math.round((Date.now()-t0)/1000);paint("running",(events.length?"Working... ":"Waiting for a GPU... ")+s+"s",split())},1000);
  let err=null;
  try{
    const res=await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(req)});
    if(!res.ok){const j=await res.json().catch(()=>({}));throw new Error(j.error||"Request failed ("+res.status+")")}
    const rd=res.body.getReader(),dec=new TextDecoder();let buf="";
    for(;;){const{done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});
      let i;while((i=buf.indexOf("\n"))>=0){const line=buf.slice(0,i).trim();buf=buf.slice(i+1);if(!line)continue;
        let o;try{o=JSON.parse(line)}catch{continue}
        if(o.type==="_request"){lastReq=o.request;continue}
        if(o.type==="_status")continue;
        if(o.type==="_error"){err=o.message;continue}
        if(o.type==="error"){err=o.message||"The model returned an error.";}
        events.push(o);paint("running",$("mline").textContent,split())}}
  }catch(e){err=e.message}
  clearInterval(timer);running=false;$("runBtn").disabled=false;
  const sp=split();rows=sp?sp.all:null;
  if(err){paint("idle","Stopped",null);showResults(null,err)}
  else{paint("done","Complete",sp);showResults(sp)}
  lastPrompt=findPrompt();$("promptBtn").disabled=false;$("rawBtn").disabled=!events.length;$("csvBtn").disabled=!rows}
$("runBtn").onclick=run;
// ---------- prompt, raw, csv ----------
function openDlg(title,text){$("dlgT").textContent=title;$("dlgBody").textContent=text;$("dlg").showModal()}
$("promptBtn").onclick=()=>openDlg("Prompt",lastPrompt||("The model server did not send the prompt text back for this run.\n\nThis is the request that was sent:\n\n"+JSON.stringify(lastReq,null,2)));
$("rawBtn").onclick=()=>openDlg("Raw output",events.map(e=>JSON.stringify(e)).join("\n"));
$("closeBtn").onclick=()=>$("dlg").close();
$("copyBtn").onclick=async()=>{try{await navigator.clipboard.writeText($("dlgBody").textContent);$("copyBtn").textContent="Copied"}catch{$("copyBtn").textContent="Select and copy"}setTimeout(()=>$("copyBtn").textContent="Copy",1500)};
$("csvBtn").onclick=()=>{const t="gene,value\n"+rows.map(r=>r.gene+","+(r.value??"")).join("\n");const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([t],{type:"text/csv"}));a.download="cellgemma_predictions.csv";a.click()};

// ---------- ask in plain English ----------
const STOP=new Set("the a an of in on to is are it its this that what who how why when does do did happen happens would will could can if cell cells lung leukemia leukaemia cancer a549 k562 drug drugs compound gene genes dose dosed treated treat treating with and or at for by my our their gene's micromolar nanomolar mm um nm show me tell give run predict prediction please then than from into out off down up knock knockdown knockout switch turn silence mute".split(" "));
const KNOWN_DRUGS=["panobinostat","imatinib","dasatinib","trametinib"];
function parseAsk(t){
  const raw=t.trim(),low=raw.toLowerCase(),o={notes:[]};
  let m=raw.match(/smiles\s*[:=]?\s*([^\s,;]{5,})/i);if(m)o.smiles=m[1];
  m=low.match(/cell\s*(?:number|no\.?|#)?\s*(\d{1,2})\b/);if(m)o.cell=Math.min(99,+m[1]);
  m=low.match(/(\d+(?:\.\d+)?)\s*(nm|nanomolar|nanomol\w*|µm|μm|um|micromolar|micromol\w*|mm|millimolar|millimol\w*)\b/);
  if(m){let v=+m[1];const u=m[2];if(/^n/.test(u))v/=1000;else if(/^m(m|illi)/.test(u))v*=1000;
    if(v<0.001||v>100){o.notes.push("The dose must be between 0.001 and 100 µM, so I used "+(v<0.001?"0.001":"100")+" µM.");v=Math.max(0.001,Math.min(100,v))}o.conc=v}
  const gm=low.match(/(?:knock(?:ing)?[\s-]*(?:out|down)|knockdown|knockout|mut(?:e|ing)|silenc(?:e|ing)|switch(?:ing)?\s+off|turn(?:ing)?\s+off|delet(?:e|ing)|remov(?:e|ing)|disabl(?:e|ing)|crispr(?:\s+on)?)\s+(?:the\s+)?(?:gene\s+)?([a-z][a-z0-9-]{1,11})\b/)
    ||low.match(/\b([a-z][a-z0-9-]{1,11})\s+(?:gene\s+)?(?:knock(?:ed)?[\s-]*(?:out|down)|knockdown|knockout|silenced|muted|deleted)\b/)
    ||low.match(/\bgene\s+([a-z][a-z0-9-]{1,11})\b/);
  if(gm&&!STOP.has(gm[1])){o.gene=gm[1].toUpperCase();return o}
  let d=KNOWN_DRUGS.find(k=>low.includes(k));
  if(!d){const dm=low.match(/(?:treat(?:ed|ing)?|dos(?:e|ed|ing)|giv(?:e|en|ing)|add(?:ed|ing)?|appl(?:y|ied|ying)|expos(?:e|ed|ing)|with|using|drug|compound|of)\s+(?:with\s+|a\s+|an\s+|the\s+|drug\s+|compound\s+)*([a-z][a-z0-9-]{3,})/);
    if(dm&&!STOP.has(dm[1]))d=dm[1];}
  if(!d){const w=(low.match(/[a-z][a-z0-9-]{4,}/g)||[]).filter(x=>!STOP.has(x));if(w.length===1)d=w[0]}
  if(d)o.drug=d.charAt(0).toUpperCase()+d.slice(1);
  return o}
function setConcSlider(c){$("conc").value=Math.max(0,Math.min(100,(Math.log10(c)+3)/5*100))}
async function ask(){
  if(running)return;const txt=$("askIn").value,u=$("askUnd");
  if(!txt.trim()){u.textContent="Type a sentence first, for example: Switch off the MYC gene.";return}
  const o=parseAsk(txt);
  if(!o.gene&&!o.drug&&!o.smiles){u.textContent="I could not find a drug or a gene in that sentence. Try naming one, for example: imatinib at 2 µM, or: knock out TP53.";return}
  const parts=[];
  if(o.gene){setMode("gene");$("gene").value=o.gene;parts.push("Switch off gene "+o.gene+" (K562 leukemia cells are used for gene knockdowns)")}
  else{setMode("drug");$("drugName").value=o.drug||"Custom compound";
    const known=CHIPS.drugs.find(([n,sm])=>sm&&n.toLowerCase()===(o.drug||"").toLowerCase());
    if(o.smiles){$("smiles").value=o.smiles;$("findMsg").textContent="Structure taken from your sentence."}
    else if(known){$("smiles").value=known[1];$("findMsg").textContent="Structure loaded."}
    else{u.textContent="Looking up the structure of "+o.drug+"...";await find();
      if(/^(Lookup failed|PubChem|That structure|Type a drug)/.test($("findMsg").textContent)){u.textContent="I could not get a structure for "+o.drug+": "+$("findMsg").textContent+" Check the spelling, or paste a SMILES into the form and press Run prediction.";return}}
    if(o.conc!=null)setConcSlider(o.conc);
    parts.push("Drug "+(o.drug||"custom")+" at "+(o.conc!=null?fmtConcOf(o.conc):fmtConc())+" µM (A549 lung cells are used for drugs)")}
  if(o.cell!=null){$("cell").value=o.cell}
  parts.push("starting cell "+$("cell").value);
  syncUI();setCaps();
  u.textContent="I understood: "+parts.join(", ")+"."+(o.notes.length?" "+o.notes.join(" "):"");
  run()}
function fmtConcOf(c){return c<1?c.toFixed(3).replace(/0+$/,"").replace(/\.$/,""):String(Math.round(c*100)/100)}
$("askBtn").onclick=ask;$("askIn").addEventListener("keydown",e=>{if(e.key==="Enter")ask()});
["What happens to a lung cell treated with imatinib at 2 µM?","Switch off the MYC gene","Give panobinostat 0.1 micromolar to cell 7","Knock out TP53 in cell 3"].forEach(t=>{const b=document.createElement("button");b.className="chip";b.textContent=t;b.onclick=()=>{$("askIn").value=t;$("askIn").focus()};$("askEx").appendChild(b)});
// ---------- start ----------
fetch("/api/config").then(r=>r.json()).then(c=>{const b=$("banner");
  if(c.demo)b.innerHTML=`<div>Demo mode: results shown here are recorded examples from earlier real runs, not live model calls.</div>`;
  else if(!c.token)b.innerHTML=`<div>No token found. Put HF_TOKEN=... in the .env file next to app.py, then restart this app.</div>`});
buildNet();setOrb();syncUI();setCaps();paint("idle","Ready",null);
$("replayBtn").onclick=()=>{const sp=split();if(sp)drawBars(sp)};
</script></body></html>
"""

if __name__ == "__main__":
    print("Hugging Face token found." if HF_TOKEN else ("Demo mode (recorded examples)." if DEMO else
          "WARNING: no token found. Create a .env file (see README.txt)."))
    threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")