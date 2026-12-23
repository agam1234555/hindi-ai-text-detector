"""FastAPI backend for the HinglishGuard web app."""
import csv
import io
import json
import random
import time
from pathlib import Path

import joblib
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from detector.attacks import ATTACK_LABELS, ATTACKS

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
app = FastAPI(title="HinglishGuard", version="1.0")
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")

_det = None
MAX_CHARS = 5000


def det():
    global _det
    if _det is None:
        _det = joblib.load(MODEL_DIR / "detector.joblib")
    return _det


class AnalyzeIn(BaseModel):
    text: str = Field(..., max_length=20000)
    alpha: float = Field(0.1, ge=0.005, le=0.25)


class AttackIn(AnalyzeIn):
    attack: str = "humanise"
    seed: int = 0


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "model_loaded": _det is not None}


@app.post("/api/analyze")
def analyze(body: AnalyzeIn):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Please enter some text.")
    t = time.perf_counter()
    out = det().analyze(text[:MAX_CHARS], alpha=body.alpha)
    if "error" in out:
        raise HTTPException(400, out["error"])
    out["truncated"] = len(text) > MAX_CHARS
    out["ms"] = round(1000 * (time.perf_counter() - t), 1)
    return out


@app.get("/api/attacks")
def attacks():
    return [{"key": k, "label": v} for k, v in ATTACK_LABELS.items()]


@app.post("/api/attack")
def attack(body: AttackIn):
    if body.attack not in ATTACKS:
        raise HTTPException(400, f"Unknown edit '{body.attack}'.")
    text = body.text.strip()[:MAX_CHARS]
    if not text:
        raise HTTPException(400, "Please enter some text.")
    edited = ATTACKS[body.attack](text, random.Random(body.seed))
    d = det()
    a, b = d.analyze(text, alpha=body.alpha), d.analyze(edited, alpha=body.alpha)
    # what a detector that never saw edited text would say (the plain n-gram baseline)
    base = d.meta.get("baseline")
    resp = {"original": text, "edited": edited, "before": a, "after": b}
    if base is not None:
        import numpy as np
        resp["baseline_before"] = round(float(1 / (1 + np.exp(-base.logit([text])[0]))), 4)
        resp["baseline_after"] = round(float(1 / (1 + np.exp(-base.logit([edited])[0]))), 4)
    return resp


@app.post("/api/batch")
async def batch(file: UploadFile = File(...), alpha: float = 0.1):
    raw = await file.read()
    if len(raw) > 2_000_000:
        raise HTTPException(400, "File too large (limit 2 MB).")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "Please upload a UTF-8 text or CSV file.")
    name = (file.filename or "").lower()
    items = []
    if name.endswith(".csv"):
        rdr = csv.DictReader(io.StringIO(content))
        cols = rdr.fieldnames or []
        col = next((c for c in cols if c and c.strip().lower() in ("text", "sentence", "content", "message")), cols[0] if cols else None)
        if col is None:
            raise HTTPException(400, "CSV needs a header row with a 'text' column.")
        items = [r.get(col, "") or "" for r in rdr]
    else:
        items = [l for l in content.splitlines()]
    items = [t.strip() for t in items if t and t.strip()][:500]
    if not items:
        raise HTTPException(400, "No text found in the file.")
    d = det()
    rows = []
    for i, t in enumerate(items, 1):
        r = d.analyze(t[:MAX_CHARS], alpha=alpha)
        if "error" in r:
            continue
        rows.append({"id": i, "text": t, "verdict": r["verdict"], "p_ai": r["p_ai"], "cmi": r["codemix"]["cmi"],
                     "hindi_share": r["codemix"]["hindi_share"], "warning": " ".join(r["warnings"])})
    return {"n": len(rows), "rows": rows,
            "summary": {k: sum(r["verdict"] == k for r in rows) for k in ("AI", "Human", "Uncertain")}}


@app.get("/api/metrics")
def metrics():
    return JSONResponse(json.loads((MODEL_DIR / "metrics.json").read_text()))


@app.get("/api/examples")
def examples():
    return JSONResponse(json.loads((MODEL_DIR / "examples.json").read_text()))


@app.on_event("startup")
def warm():
    det()
