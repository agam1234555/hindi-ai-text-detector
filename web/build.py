"""Builds the static browser version of HinglishGuard into dist-web/.

It exports the three trained models (Hinglish, Hindi, English) to compact files that web/detector.js reads,
and copies the normal web UI. No server is needed: text never leaves the visitor's browser.

  shared.json/.bin   Hindi/English word tagger, language router and edit settings (always loaded)
  <lang>.json/.bin   one detector per language, loaded only when a text needs it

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
from detector.attacks import ATTACK_LABELS, LANG_ATTACKS, SHORT  # noqa: E402
from detector.codemix import FEATURE_LABELS, FEATURE_NAMES, SMS_ONLY  # noqa: E402
from detector.router import LANGS  # noqa: E402

ALPHAS = [0.05, 0.075, 0.1, 0.15]  # the strictness settings offered by the UI
OUT = ROOT / "dist-web"
MODELS = ROOT / "models"
DIRS = {"hinglish": MODELS, "hi": MODELS / "hi", "en": MODELS / "en"}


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


def export_tagger(blob, lid):
    return {"coef": blob.add(lid.clf.coef_.ravel(), "<f4"), "bias": float(lid.clf.intercept_[0])}


def export_gate(blob):
    """The supported-language gate (detector/langgate.py), whole: dense IDF and weights over its 65,536 buckets."""
    f = MODELS / "langgate.joblib"
    if not f.exists():
        return None
    g = joblib.load(f)
    return {k: {"size": len(m.tf_char.idf_), "idf": blob.add(m.tf_char.idf_, "<f4"), "coef": blob.add(m.clf.coef_.ravel(), "<f4"),
                "bias": float(m.clf.intercept_[0]), "tau": float(g.tau[k])} for k, m in g.gates.items()}


def export_shared(blob, lid):
    """The word tagger's vocabulary is the same in every model. The router uses the Hinglish model's tagger."""
    return {
        "grams": lid.vec.get_feature_names_out().tolist(), "idf": blob.add(lid.vec.idf_, "<f4"),
        "hi": " ".join(w for w, y in lid.lexicon.items() if y), "en": " ".join(w for w, y in lid.lexicon.items() if not y),
        "router": export_tagger(blob, lid), "langs": LANGS, "gate": export_gate(blob),
        "features": [[k, FEATURE_LABELS[k]] for k in FEATURE_NAMES], "smsOnly": sorted(SMS_ONLY), "short": SHORT,
    }


def export_detector(blob, d, lang):
    return {
        "lang": lang, "ngram": export_ngram(blob, d.ngram), "baseline": export_ngram(blob, d.meta["baseline"]),
        "tagger": export_tagger(blob, d.lid),
        "scaler": {"mean": d.scaler.mean_.tolist(), "scale": d.scaler.scale_.tolist()},
        "style": {"coef": d.style_clf.coef_.ravel().tolist(), "bias": float(d.style_clf.intercept_[0])},
        "fusion": {"coef": d.fusion.coef_.ravel().tolist(), "bias": float(d.fusion.intercept_[0])},
        "human": {"mean": np.asarray(d.human_feature_mean, float).tolist(), "std": np.asarray(d.human_feature_std, float).tolist()},
        "tau": {str(a): float(d.tau(a)) for a in ALPHAS},
    }


def save(name, data, blob=None):
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    (OUT / f"{name}.json").write_text(text, encoding="utf-8")
    size = len(text.encode())
    if blob:
        (OUT / f"{name}.bin").write_bytes(b"".join(blob.parts))
        size += blob.size
    print(f"{name}: {size / 1e6:.1f} MB")


def main():
    dets = {lang: joblib.load(d / "detector.joblib") for lang, d in DIRS.items()}
    lid = dets["hinglish"].lid
    for lang, d in dets.items():
        if d.lid.lexicon != lid.lexicon or not np.array_equal(d.lid.vec.idf_, lid.vec.idf_) or d.lid.vec.vocabulary_ != lid.vec.vocabulary_:
            raise SystemExit(f"The {lang} model has a different word tagger vocabulary; retrain it with the same word lists.")

    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / "app" / "static", OUT)
    blob = Blob()
    save("shared", export_shared(blob, lid), blob)
    for lang, d in dets.items():
        blob = Blob()
        save(lang, export_detector(blob, d, lang), blob)
        shutil.copy(DIRS[lang] / "metrics.json", OUT / f"metrics-{lang}.json")
    save("attacks", {lang: [{"key": k, "label": ATTACK_LABELS[k]} for k in keys] for lang, keys in LANG_ATTACKS.items()})
    for f in ("router.json", "examples.json"):
        shutil.copy(MODELS / f, OUT / f)
    for f in ("detector.js", "api.js"):
        shutil.copy(ROOT / "web" / f, OUT / f)
    html = (OUT / "index.html").read_text(encoding="utf-8").replace("/static/", "")
    html, n = re.subn(r'(<script src="app\.js">)', r'<script src="detector.js"></script>\n<script src="api.js"></script>\n\1', html)
    if n != 1:
        raise SystemExit("index.html: could not find app.js")
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"Built {OUT.name}/")


if __name__ == "__main__":
    main()
