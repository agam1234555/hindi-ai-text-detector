"""Pick demo examples for the web app from the held-out test split (never seen in training)."""
import json
import random
from pathlib import Path

import joblib

M = Path("models")
det = joblib.load(M / "detector.joblib")
split = json.load(open(M / "test_split.json"))
test = split["test"]
rng = random.Random(7)


def pick(label, style, n, min_words=8, confident=True):
    pool = [r for r in test if r["label"] == label and r["style"] == style and len(r["text"].split()) >= min_words]
    rng.shuffle(pool)
    out = []
    for r in pool:
        p = det.proba([r["text"]])[0]
        if not confident or (p > 0.8 if label else p < 0.2):
            out.append(r["text"])
        if len(out) >= n:
            break
    if len(out) < n and confident:
        out += [x for x in pick(label, style, n, min_words, confident=False) if x not in out][:n - len(out)]
    return out


ht, at = pick(0, "tweet", 3), pick(1, "tweet", 3)
hc, ac = pick(0, "chat", 3, 5), pick(1, "chat", 3, 5)
mixed = " ".join([ht[0].rstrip(".") + ".", at[0], ac[0], hc[0].rstrip(".") + "."])
ex = {
    "detect": [
        {"title": "Human tweet", "text": ht[1]},
        {"title": "AI tweet", "text": at[1]},
        {"title": "Human chat", "text": hc[1]},
        {"title": "AI chat", "text": ac[1]},
        {"title": "Mixed: human + AI", "text": mixed},
    ],
    "ai_samples": pick(1, "tweet", 12, 10),
    "batch_sample": ht + at + hc + ac,
}
json.dump(ex, open(M / "examples.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(ex, ensure_ascii=False, indent=1)[:1500])
