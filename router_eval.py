"""Check the automatic language router on raw texts that were NOT filtered by the router's own rule.
Main test: Google Hinglish-TOP gives the same assistant requests written by people in Hinglish
(cs_query) and in English (en_query), so the true language is known by construction. Also English
tweets/chat (TweetEval, DailyDialog), Hindi passages (IndicDetect), and, as a harder case, Hinglish
social-media corpora (SentiMix, hinglishNorm), which also contain many fully English messages.
1,000 texts per set, fixed seed."""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import joblib

from detector.router import detect_language
from detector.text import clean, split_sentences

D = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
IND = Path(sys.argv[2] if len(sys.argv) > 2 else "data/raw/IndicDetect")
lid = joblib.load("models/detector.joblib").lid
rng = random.Random(3)
H = json.load(open(D / "data_human.json"))
E = json.load(open(D / "en/data_human_en.json"))
hing = [x["text"] for x in H if x["source"] in ("sentimix_tweet", "hinglishnorm_chat")]
eng = [x["text"] for x in E if x["source"] in ("tweeteval_tweet", "dailydialog_chat")]
hin = []
for d in json.load(open(IND / "Benchmark_Data/Task_Data/In_Distribution/Hindi/Test.json", encoding="utf-8")):
    ss = split_sentences(clean(d["text"]))
    if ss:
        hin.append(" ".join(ss[:2]))
top_cs, top_en = [], []
for r in csv.DictReader(open(D / "raw/google-research-datasets_Hinglish-TOP-Dataset/Dataset/Human Annotated Data/test.tsv", encoding="utf-8"), delimiter="\t"):
    top_cs.append(r["cs_query"]); top_en.append(r["en_query"])
idx = rng.sample(range(len(top_cs)), 1000)
SETS = [("Hinglish requests (Hinglish-TOP, code-switched)", "hinglish", [top_cs[i] for i in idx], True),
        ("Same requests in English (Hinglish-TOP)", "en", [top_en[i] for i in idx], True),
        ("English tweets and chat (TweetEval, DailyDialog)", "en", rng.sample(eng, 1000), True),
        ("Hindi passages (IndicDetect)", "hi", rng.sample(hin, 1000), True),
        ("Hinglish social media (SentiMix, hinglishNorm), noisy labels", "hinglish", rng.sample(hing, 1000), False)]
out = {"sets": [], "n": 0, "acc": 0}
ok = 0
for name, lang, ts, main in SETS:
    c = Counter(detect_language(t, lid)[0] for t in ts)
    acc = round(100 * c.get(lang, 0) / len(ts), 1)
    out["sets"].append({"name": name, "true": lang, "n": len(ts), "to": {k: c.get(k, 0) for k in ("hinglish", "hi", "en")},
                        "acc": acc, "in_total": main})
    if main:
        ok += c.get(lang, 0)
        out["n"] += len(ts)
out["acc"] = round(100 * ok / out["n"], 1)
json.dump(out, open("models/router.json", "w"), indent=2)
print(json.dumps(out))
