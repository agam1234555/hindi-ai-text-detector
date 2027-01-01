"""FastAPI backend for the HinglishGuard web app: one detector per language (Hinglish, English,
Hindi) and a router that picks the right one for each text."""
import csv
import io
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from detector.attacks import ATTACK_LABELS, ATTACKS, LANG_ATTACKS
from detector.router import LANGS, UNSUPPORTED, detect_language

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
PATHS = {"hinglish": MODEL_DIR, "en": MODEL_DIR / "en", "hi": MODEL_DIR / "hi"}
app = FastAPI(title="HinglishGuard", version="2.0")
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")

_dets = {}
MAX_CHARS = 5000
_gate = []


def gate():
    """The supported-language gate (models/langgate.joblib); None if that file is missing."""
    if not _gate:
        f = MODEL_DIR / "langgate.joblib"
        _gate.append(joblib.load(f) if f.exists() else None)
    return _gate[0]


def det(lang="hinglish"):
    if lang not in _dets:
        _dets[lang] = joblib.load(PATHS[lang] / "detector.joblib")
    return _dets[lang]


def available():
    return [l for l in LANGS if (PATHS[l] / "detector.joblib").exists()]


def route(text, lang):
    """Return (language used, was it chosen automatically, router evidence)."""
    if lang in LANGS and lang in available():
        return lang, False, None
    found, ev = detect_language(text, det("hinglish").lid, gate())
    if found == UNSUPPORTED:
        return found, True, ev
    if found not in available():
        found = "hinglish"
    return found, True, ev


class AnalyzeIn(BaseModel):
    text: str = Field(..., max_length=20000)
    alpha: float = Field(0.1, ge=0.005, le=0.25)
    lang: str = "auto"


class AttackIn(AnalyzeIn):
    attack: str = "humanise"
    seed: int = 0


def run(text, alpha, lang):
    used, auto, ev = route(text, lang)
    if used == UNSUPPORTED:
        return {"unsupported": True, "lang": used, "lang_name": "Not supported", "lang_auto": True, "lang_evidence": ev,
                "reason": ev["reason"]}
    out = det(used).analyze(text, alpha=alpha)
    if "error" in out:
        raise HTTPException(400, out["error"])
    out.update({"lang": used, "lang_name": LANGS[used], "lang_auto": auto, "lang_evidence": ev})
    return out


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "models_loaded": sorted(_dets), "languages": available()}


@app.get("/api/languages")
def languages():
    return [{"key": l, "name": LANGS[l]} for l in available()]


@app.post("/api/analyze")
def analyze(body: AnalyzeIn):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Please enter some text.")
    t = time.perf_counter()
    out = run(text[:MAX_CHARS], body.alpha, body.lang)
    out["truncated"] = len(text) > MAX_CHARS
    out["ms"] = round(1000 * (time.perf_counter() - t), 1)
    return out


@app.get("/api/attacks")
def attacks(lang: str = "hinglish"):
    keys = LANG_ATTACKS.get(lang, list(ATTACKS))
    return [{"key": k, "label": ATTACK_LABELS[k]} for k in keys]


@app.post("/api/attack")
def attack(body: AttackIn):
    if body.attack not in ATTACKS:
        raise HTTPException(400, f"Unknown edit '{body.attack}'.")
    text = body.text.strip()[:MAX_CHARS]
    if not text:
        raise HTTPException(400, "Please enter some text.")
    used, auto, ev = route(text, body.lang)
    if used == UNSUPPORTED:
        raise HTTPException(400, ev["reason"] + " Pick a language above to try anyway.")
    edited = ATTACKS[body.attack](text, random.Random(body.seed))
    d = det(used)
    a, b = d.analyze(text, alpha=body.alpha), d.analyze(edited, alpha=body.alpha)
    if "error" in a or "error" in b:   # e.g. only numbers and punctuation, which the edit removes
        raise HTTPException(400, a.get("error") or b["error"])
    resp = {"original": text, "edited": edited, "before": a, "after": b, "lang": used, "lang_name": LANGS[used],
            "lang_auto": auto}
    base = d.meta.get("baseline")   # the plain word n-gram model, never trained on edited text
    if base is not None:
        resp["baseline_before"] = round(float(1 / (1 + np.exp(-base.logit([text])[0]))), 4)
        resp["baseline_after"] = round(float(1 / (1 + np.exp(-base.logit([edited])[0]))), 4)
    return resp


def score_batch(items, alpha, lang):
    """One row per text, in the order of the file. Texts are grouped by language and scored together."""
    groups = {}
    for i, t in enumerate(items):
        groups.setdefault(route(t[:MAX_CHARS], lang)[0], []).append(i)
    rows = [None] * len(items)
    for i in groups.pop(UNSUPPORTED, []):
        rows[i] = {"id": i + 1, "text": items[i], "language": "Not supported", "verdict": "Skipped", "p_ai": None,
                   "cmi": None, "hindi_share": None, "warning": "Not Hinglish, English or Hindi, so it was not scored."}
    for used, idx in groups.items():
        for i, r in zip(idx, det(used).classify_many([items[i][:MAX_CHARS] for i in idx], alpha)):
            if r:
                rows[i] = {"id": i + 1, "text": items[i], "language": LANGS[used], "verdict": r["verdict"],
                           "p_ai": r["p_ai"], "cmi": r["cmi"], "hindi_share": r["hindi_share"],
                           "warning": " ".join(r["warnings"])}
    return [r for r in rows if r]


@app.post("/api/batch")
async def batch(file: UploadFile = File(...), alpha: float = 0.1, lang: str = "auto"):
    raw = await file.read()
    if len(raw) > 2_000_000:
        raise HTTPException(400, "File too large (limit 2 MB).")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "Please upload a UTF-8 text or CSV file.")
    name = (file.filename or "").lower()
    if name.endswith(".csv"):
        rdr = csv.DictReader(io.StringIO(content))
        cols = rdr.fieldnames or []
        col = next((c for c in cols if c and c.strip().lower() in ("text", "sentence", "content", "message")), cols[0] if cols else None)
        if col is None:
            raise HTTPException(400, "CSV needs a header row with a 'text' column.")
        items = [r.get(col, "") or "" for r in rdr]
    else:
        items = content.splitlines()
    items = [t.strip() for t in items if t and t.strip()][:500]
    if not items:
        raise HTTPException(400, "No text found in the file.")
    # Scoring is CPU work: on the event loop it would freeze every other request until the file is done.
    rows = await run_in_threadpool(score_batch, items, alpha, lang)
    return {"n": len(rows), "rows": rows,
            "summary": {k: sum(r["verdict"] == k for r in rows) for k in ("AI", "Human", "Uncertain")},
            "languages": {**{LANGS[l]: sum(r["language"] == LANGS[l] for r in rows) for l in LANGS},
                          "Not supported": sum(r["language"] == "Not supported" for r in rows)}}


@app.get("/api/metrics")
def metrics(lang: str = "hinglish"):
    if lang not in LANGS or not (PATHS[lang] / "metrics.json").exists():
        raise HTTPException(404, "No results for that language.")
    return JSONResponse(json.loads((PATHS[lang] / "metrics.json").read_text(encoding="utf-8")))


@app.get("/api/router")
def router_results():
    return JSONResponse(json.loads((MODEL_DIR / "router.json").read_text(encoding="utf-8")))


@app.get("/api/examples")
def examples():
    return JSONResponse(json.loads((MODEL_DIR / "examples.json").read_text(encoding="utf-8")))


@app.on_event("startup")
def warm():
    for l in available():
        det(l)
