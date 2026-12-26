"""The browser version must give the same answers as the Python detector."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from detector.attacks import normalise  # noqa: E402

ODD = ["ok", "Kya!!! http://t.co/abc @user_1 RT yaar… 😂 #mast 12,000 rupaye", "यह हिंदी है aur yeh nahi, samjhe?", "The meeting is at five tomorrow evening.",
       "sooooo gooood yr bht mst", "“Haan” bola usne’ — naïve café Ünal\n\nchal thik h. Phir milte hain! Kal?", "a", "x " * 95, "١٢٣ number test kar rahe hai bhai"]
NODE = """
const fs=require('fs');const H=require(process.argv[1]+'/detector.js');
const b=fs.readFileSync(process.argv[1]+'/model.bin');const d=H.create(JSON.parse(fs.readFileSync(process.argv[1]+'/model.json')),b.buffer.slice(b.byteOffset,b.byteOffset+b.length));
const t=JSON.parse(fs.readFileSync(0));
console.log(JSON.stringify(t.map(x=>({a:[0.05,0.1].map(k=>d.analyze(x,k)),p:d.proba(x),b:d.baseline(x),n:d.attack(x,'normalise').edited}))));
"""


@pytest.fixture(scope="module")
def results():
    if not shutil.which("node"):
        pytest.skip("Node.js is needed for this test")
    subprocess.run([sys.executable, str(ROOT / "web" / "build.py")], check=True)
    raw = json.loads((ROOT / "models" / "test_split.json").read_text(encoding="utf-8"))
    texts = [r["text"] for part in raw.values() for r in part] + ODD
    out = subprocess.run(["node", "-e", NODE, str(ROOT / "dist-web")], input=json.dumps(texts).encode(), capture_output=True, check=True)
    return texts, json.loads(out.stdout), joblib.load(ROOT / "models" / "detector.joblib")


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


def same(a, b, tol=1.1e-3):
    """Equal up to rounding of the last displayed digit (the Code-Mixing Index has one decimal, the rest three or more)."""
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], 0.101 if k == "cmi" else tol) for k in b)
    if isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    return abs(a - b) <= tol if isinstance(b, float) else a == b
