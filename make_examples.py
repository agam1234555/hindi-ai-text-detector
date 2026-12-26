"""Pick demo examples for the web app from each language's held-out test split (never seen in training)."""
import json
import random
from pathlib import Path

import joblib

M = Path("models")
DIRS = {"hinglish": M, "en": M / "en", "hi": M / "hi"}
STYLES = {"hinglish": [("tweet", "tweet"), ("chat", "chat")], "en": [("tweet", "tweet"), ("chat", "chat")],
          "hi": [("News Writing", "news"), ("Movie Reviews", "review")]}
NAMES = {"hinglish": "Hinglish", "en": "English", "hi": "Hindi"}
rng = random.Random(7)
ex = {"detect": {}, "ai_samples": {}, "batch_sample": []}
for lang, d in DIRS.items():
    if not (d / "detector.joblib").exists():
        continue
    det = joblib.load(d / "detector.joblib")
    test = json.load(open(d / "test_split.json"))["test"]

    def pick(label, style, n, min_words=8, confident=True):
        pool = [r for r in test if r["label"] == label and r["style"] == style and len(r["text"].split()) >= min_words]
        rng.shuffle(pool)
        out = []
        for r in pool:
            p = det.proba([r["text"]])[0]
            if not confident or (p > 0.85 if label else p < 0.15):
                out.append(r["text"])
            if len(out) >= n:
                break
        if len(out) < n and confident:
            out += [x for x in pick(label, style, n, min_words, confident=False) if x not in out][:n - len(out)]
        return out

    (s1, n1), (s2, n2) = STYLES[lang]
    mw = 5 if lang != "hi" else 15
    h1, a1, h2, a2 = pick(0, s1, 3), pick(1, s1, 3), pick(0, s2, 3, mw), pick(1, s2, 3, mw)
    mixed = " ".join([h1[0].rstrip(".।") + (" ।" if lang == "hi" else "."), a1[0], a2[0], h2[0]])
    ex["detect"][lang] = [
        {"title": f"Human {n1}", "text": h1[1]}, {"title": f"AI {n1}", "text": a1[1]},
        {"title": f"Human {n2}", "text": h2[1]}, {"title": f"AI {n2}", "text": a2[1]},
        {"title": "Mixed: human + AI", "text": mixed},
    ]
    ex["ai_samples"][lang] = pick(1, s1, 8, 10) + pick(1, s2, 4, mw)
    ex["batch_sample"] += [h1[2], a1[2], h2[2], a2[2]]
json.dump(ex, open(M / "examples.json", "w"), ensure_ascii=False, indent=2)
print({k: len(v) for k, v in ex["detect"].items()}, len(ex["batch_sample"]))
