"""Builds the static browser version of HinglishGuard into dist-web/.

It exports the trained model to two compact files (model.json + model.bin) that web/detector.js reads,
and copies the normal web UI. No server is needed: text never leaves the visitor's browser.

    python web/build.py
"""
import json
import re
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from detector.attacks import SHORT  # noqa: E402
from detector.codemix import FEATURE_LABELS, FEATURE_NAMES, SMS_ONLY  # noqa: E402

ALPHAS = [0.05, 0.075, 0.1, 0.15]  # the strictness settings offered by the UI
OUT = ROOT / "dist-web"


class Blob:
    """Appends arrays to one little-endian file and remembers where each one starts."""

    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, arr, dtype):
        raw = np.asarray(arr, dtype=dtype).tobytes()
        ref = {"at": self.size, "n": len(arr)}
        raw += b"\0" * (-len(raw) % 4)
        self.parts.append(raw)
        self.size += len(raw)
        return ref


def export_block(blob, tfidf, coef):
    """Only n-grams seen in training have a weight. All others share one IDF value, needed for the vector length."""
    idf = tfidf.idf_
    idx = np.flatnonzero(coef)
    rest = np.delete(idf, idx)
    if not np.allclose(rest, rest[0]):
        raise SystemExit("Unexpected model: n-grams without a weight have different IDF values.")
    return {"size": len(idf), "idfUnseen": float(rest[0]), "idx": blob.add(idx, "<u4"),
            "idf": blob.add(idf[idx], "<f4"), "coef": blob.add(coef[idx], "<f4")}


def export_ngram(blob, m):
    coef, at, out = m.clf.coef_.ravel(), 0, {"bias": float(m.clf.intercept_[0])}
    for name, used, tf in (("char", m.use_char, m.tf_char), ("word", m.use_word, m.tf_word)):
        if used:
            out[name] = export_block(blob, tf, coef[at:at + len(tf.idf_)])
            at += len(tf.idf_)
    return out


def main():
    d = joblib.load(ROOT / "models" / "detector.joblib")
    blob = Blob()
    vec, clf = d.lid.vec, d.lid.clf
    grams = vec.get_feature_names_out().tolist()
    model = {
        "ngram": export_ngram(blob, d.ngram),
        "baseline": export_ngram(blob, d.meta["baseline"]),
        "lid": {"grams": grams, "idf": blob.add(vec.idf_, "<f4"), "coef": blob.add(clf.coef_.ravel(), "<f4"),
                "bias": float(clf.intercept_[0]),
                "hi": " ".join(w for w, y in d.lid.lexicon.items() if y), "en": " ".join(w for w, y in d.lid.lexicon.items() if not y)},
        "scaler": {"mean": d.scaler.mean_.tolist(), "scale": d.scaler.scale_.tolist()},
        "style": {"coef": d.style_clf.coef_.ravel().tolist(), "bias": float(d.style_clf.intercept_[0])},
        "fusion": {"coef": d.fusion.coef_.ravel().tolist(), "bias": float(d.fusion.intercept_[0])},
        "human": {"mean": np.asarray(d.human_feature_mean, float).tolist(), "std": np.asarray(d.human_feature_std, float).tolist()},
        "tau": {str(a): float(d.tau(a)) for a in ALPHAS},
        "features": [[k, FEATURE_LABELS[k]] for k in FEATURE_NAMES],
        "smsOnly": sorted(SMS_ONLY), "short": SHORT,
    }

    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / "app" / "static", OUT)
    (OUT / "model.json").write_text(json.dumps(model, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    (OUT / "model.bin").write_bytes(b"".join(blob.parts))
    for f in ("metrics.json", "examples.json"):
        shutil.copy(ROOT / "models" / f, OUT / f)
    for f in ("detector.js", "api.js"):
        shutil.copy(ROOT / "web" / f, OUT / f)
    html = (OUT / "index.html").read_text(encoding="utf-8").replace("/static/", "")
    html, n = re.subn(r'(<script src="app\.js">)', r'<script src="detector.js"></script>\n<script src="api.js"></script>\n\1', html)
    if n != 1:
        raise SystemExit("index.html: could not find app.js")
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"Built {OUT.name}/: model.json {(OUT / 'model.json').stat().st_size / 1e6:.1f} MB, model.bin {blob.size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
