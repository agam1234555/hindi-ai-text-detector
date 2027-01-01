"""Outside test of language handling: WiLI-2018 test paragraphs (never used for training or thresholds), cut to
3-30-word snippets, 200 per language for 27 languages, plus this project's own held-out test texts, which must
still be accepted and routed to the right detector.  python langgate_eval.py WILI_DIR SPLITS_DIR"""
import json, random, sys
from collections import Counter
from pathlib import Path
import joblib, pandas as pd
from detector.router import detect_language

W, S = Path(sys.argv[1]), Path(sys.argv[2])
labels = {int(a): b for a, b in (l.split(" ", 1) for l in (W / "labels.txt").read_text().split("\n") if l)}
lid = joblib.load("models/detector.joblib").lid
gate = joblib.load("models/langgate.joblib")
rng = random.Random(1)
d = pd.read_parquet(W / "wili_test.parquet"); d["lang"] = d.label.map(labels)
LANGS = "hin eng mar nep san bho mai new ben tam tel kan mal guj pan ori urd fra spa deu ita por nld tur ind swa tgl".split()
def snip(t):
    ws = t.split(); n = rng.randint(3, 30); i = rng.randint(0, max(0, len(ws) - n)); return " ".join(ws[i:i + n])
res = {"wili": {}, "ours": {}}
for L in LANGS:
    ts = [snip(t) for t in d[d.lang == L].sample(200, random_state=0).sentence]
    want = {"hin": "hi", "eng": "en"}.get(L, "other")
    for name, g in (("before", None), ("after", gate)):
        c = Counter(detect_language(t, lid, g)[0] for t in ts)
        res["wili"].setdefault(L, {})[name] = {"correct": c[want] / len(ts), "counts": dict(c)}
for lang, f in (("hinglish", "splits_full.json"), ("en", "splits_full_en.json"), ("hi", "splits_full_hi.json")):
    ts = [r["text"] for r in json.load(open(S / f))["split"]["test"]]
    for name, g in (("before", None), ("after", gate)):
        c = Counter(detect_language(t, lid, g)[0] for t in ts)
        res["ours"].setdefault(lang, {})[name] = {"correct": c[lang] / len(ts), "rejected": c["other"] / len(ts), "n": len(ts)}
oth = [L for L in LANGS if L not in ("hin", "eng")]
for name in ("before", "after"):
    res[f"other_caught_{name}"] = sum(res["wili"][L][name]["correct"] for L in oth) / len(oth)
for L in LANGS: print(L, {k: round(v["correct"], 3) for k, v in res["wili"][L].items()}, res["wili"][L]["after"]["counts"])
for l, v in res["ours"].items(): print(l, v)
print("other languages caught: before", round(res["other_caught_before"], 3), "after", round(res["other_caught_after"], 3))
json.dump(res, open("models/langgate_test.json", "w"), indent=1)
