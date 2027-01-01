"""The browser version must give the same answers as the Python app, in all three languages."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.main import app  # noqa: E402
from detector.attacks import normalise, typos  # noqa: E402
from detector.router import detect_language  # noqa: E402


def test_other_languages_rejected():
    gate = joblib.load(ROOT / "models" / "langgate.joblib")
    lid = joblib.load(DIRS["hinglish"] / "detector.joblib").lid
    for t in ODD[-5:]:
        assert detect_language(t, lid, gate)[0] == "other", t
    for t, want in (("yaar kal milte hain, bahut kaam hai", "hinglish"), ("See you tomorrow, I have a lot of work.", "en"),
                    ("मैं कल दिल्ली जा रहा हूँ।", "hi")):
        assert detect_language(t, lid, gate)[0] == want, t

DIRS = {"hinglish": ROOT / "models", "hi": ROOT / "models" / "hi", "en": ROOT / "models" / "en"}
ODD = ["ok", "Kya!!! http://t.co/abc @user_1 RT yaar… 😂 #mast 12,000 rupaye", "यह हिंदी है aur yeh nahi, samjhe?", "The meeting is at five tomorrow evening.",
       "sooooo gooood yr bht mst", "“Haan” bola usne’ — naïve café Ünal\n\nchal thik h. Phir milte hain! Kal?", "a", "x " * 95, "١٢٣ number test kar rahe hai bhai",
       "क्या हुआ? कुछ नहीं। सब ठीक है॥ १२३ और 45, ज़रूर!", "हाँ", "मैंने meeting cancel कर दी। Please बता देना।", "ि अजीब शुरुआत", "फ़िल्म क़रीब-क़रीब ख़त्म… बहुऽऽऽत अच्छी थी",
       "you're right, don't worry", "12 34 theek !!",
       # other languages: the gate must reject them the same way in both versions
       "Bonjour, je voudrais réserver une table pour deux personnes ce soir.", "मी उद्या पुण्याला जाणार आहे आणि तिथे माझ्या मित्राला भेटणार आहे.",
       "আমি আজ বাজারে যাব এবং মাছ কিনব।", "நான் நாளை சென்னைக்கு போகிறேன்", "Saya akan pergi ke pasar besok pagi bersama ibu."]
NODE = """
const fs=require('fs'),dir=process.argv[1],H=require(dir+'/detector.js');
const load=n=>{const b=fs.readFileSync(dir+'/'+n+'.bin');return [JSON.parse(fs.readFileSync(dir+'/'+n+'.json')),b.buffer.slice(b.byteOffset,b.byteOffset+b.length)]};
const s=H.createShared(...load('shared')),out={};
for(const [lang,t] of Object.entries(JSON.parse(fs.readFileSync(0)))){
  const d=H.create(...load(lang),s);
  out[lang]=t.map(x=>({a:[0.05,0.1].map(k=>d.analyze(x,k)),p:d.proba(x),b:d.baseline(x),n:d.attack(x,'normalise').edited,r:s.detectLanguage(x)}));
}
console.log(JSON.stringify(out));
"""
# Runs web/api.js as the page does: files come from dist-web, calls go through window.fetch.
NODE_API = """
const fs=require('fs'),dir=process.argv[1];
globalThis.window=globalThis;globalThis.location={href:'http://localhost/'};
globalThis.fetch=async f=>fs.existsSync(dir+'/'+f)?new Response(fs.readFileSync(dir+'/'+f)):new Response('',{status:404});
globalThis.HinglishGuard=require(dir+'/detector.js');
require(dir+'/api.js');
(async()=>{const out=[];
for(const [path,body,csv] of JSON.parse(fs.readFileSync(0))){
  let b=body&&JSON.stringify(body);if(csv){b=new FormData();b.append('file',new File([csv],'a.csv'))}
  const r=await window.fetch(path,{body:b});out.push([r.status,await r.json()]);
}
console.log(JSON.stringify(out));})();
"""


def node(script, data):
    return json.loads(subprocess.run(["node", "-e", script, str(ROOT / "dist-web")], input=json.dumps(data).encode(), capture_output=True, check=True).stdout)


@pytest.fixture(scope="module")
def site():
    if not shutil.which("node"):
        pytest.skip("Node.js is needed for this test")
    subprocess.run([sys.executable, str(ROOT / "web" / "build.py")], check=True)


def load_texts():
    examples = json.loads((ROOT / "models" / "examples.json").read_text(encoding="utf-8"))
    texts = {lang: [e["text"] for e in examples["detect"][lang]] + examples["ai_samples"][lang] + examples["batch_sample"] + ODD for lang in DIRS}
    split = json.loads((ROOT / "models" / "test_split.json").read_text(encoding="utf-8"))
    texts["hinglish"] += [r["text"] for part in split.values() for r in part]
    for f in sorted((ROOT / "data" / "en").glob("gen_en_*.jsonl")):
        texts["en"] += [json.loads(line)["text"] for line in f.read_text(encoding="utf-8").splitlines()[::8]]
    texts["hi"] += [f(t) for t in texts["hi"] if any("\u0900" <= c <= "\u097F" for c in t) for f in (normalise, typos)]
    return {lang: [t for t in ts if t.strip()] for lang, ts in texts.items()}


@pytest.fixture(scope="module")
def all_results(site):
    texts = load_texts()
    return texts, node(NODE, texts)


@pytest.fixture(scope="module", params=list(DIRS))
def results(request, all_results):
    texts, js = all_results
    return texts[request.param], js[request.param], joblib.load(DIRS[request.param] / "detector.joblib")


def test_scores_match(results):
    texts, js, det = results
    base = det.meta["baseline"].logit(texts)
    np.testing.assert_allclose([r["p"] for r in js], det.proba(texts), atol=1e-5)
    np.testing.assert_allclose([r["b"] for r in js], 1 / (1 + np.exp(-base)), atol=1e-5)


def test_full_analysis_matches(results):
    texts, js, det = results
    for text, r in zip(texts, js):
        for alpha, got in zip((0.05, 0.1), r["a"]):
            want = det.analyze(text, alpha)
            assert same(got, want), (text, got, want)


def test_normalise_edit_matches(results):
    texts, js, _ = results
    assert [r["n"] for r in js] == [normalise(t) for t in texts]


def test_router_matches(all_results):
    texts, js = all_results
    lid = joblib.load(DIRS["hinglish"] / "detector.joblib").lid
    gate = joblib.load(ROOT / "models" / "langgate.joblib")
    for lang in DIRS:
        for text, r in zip(texts[lang], js[lang]):
            assert same(r["r"], list(detect_language(text, lid, gate))), text


def test_browser_api_matches_server(site):
    texts = {"hinglish": "Yaar kal ka plan kya hai? Mujhe batao.", "hi": "कल का प्लान रद्द हो गया। अब क्या करें?", "en": "The plan for tomorrow is cancelled. What should we do?"}
    csv = "id,text\n" + "".join(f'{i},"{t}"\n' for i, t in enumerate(texts.values()))
    calls = [[f"/api/{p}?lang={lang}", None, None] for p in ("metrics", "attacks") for lang in [*DIRS, "xx"][: 4 if p == "metrics" else 3]]
    calls += [["/api/router", None, None], ["/api/examples", None, None]]
    calls += [["/api/analyze", {"text": t, "alpha": 0.1, "lang": pick}, None] for t in texts.values() for pick in ("auto", *DIRS)]
    calls += [["/api/analyze", {"text": " ", "alpha": 0.1}, None]]
    calls += [["/api/attack", {"text": t, "attack": "normalise", "alpha": 0.1, "lang": lang}, None] for lang, t in texts.items()]
    calls += [["/api/attack", {"text": "12 34 !!", "attack": "normalise", "alpha": 0.1, "lang": "en"}, None]]
    calls += [["/api/batch?alpha=0.1&lang=auto", None, csv]]
    got = node(NODE_API, calls)
    with TestClient(app) as client:
        for (path, body, file), (status, data) in zip(calls, got, strict=True):
            r = client.post(path, files={"file": ("a.csv", file, "text/csv")}) if file else client.post(path, json=body) if body else client.get(path)
            want = r.json()
            assert (status == 200) == (r.status_code == 200), (path, status, data)
            if status == 200:
                for d in (data, want):
                    if isinstance(d, dict):
                        d.pop("ms", None)
                assert same(data, want), (path, body, data, want)
                if body and body.get("lang") == "auto":
                    assert texts[data["lang"]] == body["text"]


ROUNDED = {"cmi": 0.101, "z_vs_human": 0.0101}  # shown with one and two decimals, the rest with three or more


def same(a, b, tol=1.1e-3):
    """Equal up to rounding of the last displayed digit (or one part in a million for very large values)."""
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], ROUNDED.get(k, tol)) for k in b)
    if isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    return abs(a - b) <= max(tol, 1e-6 * abs(b)) if isinstance(b, float) else a == b
