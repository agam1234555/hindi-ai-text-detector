"""Train and test the supported-language gate (detector/langgate.py).

Other languages: WiLI-2018 (Thoma 2018), Wikipedia paragraphs in 235 languages, from the Hugging Face copy
MartinThoma/wili_2018. Its train half is used for training (80%) and threshold choice (20%); its test half is
only used for the final check. Supported languages: this project's own train/valA texts (train) and valB (threshold),
plus WiLI's Hindi and English paragraphs. Paragraphs are cut into snippets of 3-30 words, because users paste short texts.

    python langgate_train.py WILI_DIR SPLITS_DIR
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from detector.langgate import LangGate, script_shares
from sklearn.feature_extraction.text import HashingVectorizer

from detector.model import NgramModel

BITS = 16  # 65,536 buckets: small enough to ship whole to the browser demo (about 0.5 MB per gate)

W, S = Path(sys.argv[1]), Path(sys.argv[2])
rng = random.Random(0)
labels = {int(a): b for a, b in (l.split(" ", 1) for l in (W / "labels.txt").read_text().split("\n") if l)}
POS_BOOST = int(__import__("os").environ.get("POS_BOOST", "8"))
SKIP = {"hif"}  # Fiji Hindi is Hindi in Roman letters: neither clearly "other" nor one of our sets


def snippets(text, k):
    ws = text.split()
    out = []
    for _ in range(k):
        n = rng.randint(3, 30)
        i = rng.randint(0, max(0, len(ws) - n))
        out.append(" ".join(ws[i:i + n]))
    return out


def wili(split):
    d = pd.read_parquet(W / f"wili_{split}.parquet")
    d["lang"] = d.label.map(labels)
    d = d[~d.lang.isin(SKIP)]
    d["script"] = [next(iter(script_shares(t)[0]), None) for t in d.sentence]
    return d


tr = wili("train")
tr = tr.sample(frac=1, random_state=0)
cut = int(0.8 * len(tr))
wtr, wva = tr.iloc[:cut], tr.iloc[cut:]
ours = {l: json.load(open(S / f)) ["split"] for l, f in (("hinglish", "splits_full.json"), ("en", "splits_full_en.json"), ("hi", "splits_full_hi.json"))}
POS = {"Latin": ("eng", ("hinglish", "en")), "Devanagari": ("hin", ("hi",))}


def build(script, wdf, our_splits, k):
    keep_lang, our = POS[script]
    X, y = [], []
    for t, lang in zip(wdf.sentence[wdf.script == script], wdf.lang[wdf.script == script]):
        # the supported language gets more snippets per paragraph: one language against ~100 others
        for s in snippets(t, k * POS_BOOST if lang == keep_lang else k):
            X.append(s); y.append(int(lang == keep_lang))
    for l in our:
        for sp in our_splits:
            for r in ours[l][sp]:
                X.append(r["text"]); y.append(1)
    return X, y


gates, tau, report = {}, {}, {}
for script in POS:
    X, y = build(script, wtr, ("train", "valA"), 2)
    # supported texts are few next to ~100 other languages, class_weight="balanced" in NgramModel evens this out
    hv = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=2 ** BITS, alternate_sign=False, norm=None, lowercase=True)
    m = NgramModel(use_word=False, C=1.0, hv_char=hv).fit(X, y)
    Xv, yv = build(script, wva, ("valB",), 1)
    p = 1 / (1 + np.exp(-m.logit(Xv)))
    yv = np.array(yv)
    # threshold: reject at most 1% of supported validation texts
    tau[script] = float(np.quantile(p[yv == 1], 0.01))
    report[script] = {"n_train": len(X), "n_val": len(Xv), "tau": tau[script],
                      "val_false_reject": float((p[yv == 1] < tau[script]).mean()),
                      "val_other_caught": float((p[yv == 0] < tau[script]).mean())}
    gates[script] = m
    print(script, report[script], flush=True)

gate = LangGate(gates, tau)
joblib.dump(gate, "models/langgate.joblib", compress=3)
json.dump(report, open("models/langgate_val.json", "w"), indent=1)
