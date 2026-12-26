"""Human English data in the same three styles as the Hinglish set:
tweets = TweetEval sentiment (Rosenthal et al., 2017; Barbieri et al., 2020),
chats  = DailyDialog utterances (Li et al., 2017),
commands = English side of Google Hinglish-TOP (en_query)."""
import csv, json, random, re, sys
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent / "raw"
TOP = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "google-research-datasets_Hinglish-TOP-Dataset"
def clean(t):
    t = re.sub(r"https?://\S+", " ", t); t = re.sub(r"@\w+", " ", t); t = t.replace("#", " ")
    t = re.sub(r"\s+([.,!?;:’'])", r"\1", t); t = re.sub(r"\s+", " ", t).strip()
    return t
def ascii_ok(t): return sum(ord(c) < 128 for c in t) / max(len(t), 1) > 0.97
out = []
for t in pd.read_parquet(R / "sentiment/train-00000-of-00001.parquet")["text"]:
    t = clean(t)
    if 6 <= len(t.split()) <= 60 and ascii_ok(t): out.append({"text": t, "label": 0, "source": "tweeteval_tweet", "style": "tweet"})
for line in open(R / "dd/train/dialogues_train.txt", encoding="utf-8"):
    for u in line.split("__eou__"):
        u = clean(u.replace(" ’ ", "’").replace(" ' ", "'"))
        if 4 <= len(u.split()) <= 30 and ascii_ok(u): out.append({"text": u, "label": 0, "source": "dailydialog_chat", "style": "chat"})
for split in ["train", "validation", "test"]:
    for r in csv.DictReader(open(TOP / f"Dataset/Human Annotated Data/{split}.tsv", encoding="utf-8"), delimiter="\t"):
        t = clean(r["en_query"])
        if len(t.split()) >= 4: out.append({"text": t, "label": 0, "source": "hinglishtop_en_command", "style": "command"})
seen, ded = set(), []
for x in out:
    k = x["text"].lower()
    if k not in seen: seen.add(k); ded.append(x)
random.Random(0).shuffle(ded)
json.dump(ded, open(Path(__file__).resolve().parent / "data_human_en.json", "w"), ensure_ascii=False)
from collections import Counter; print(len(ded), Counter(x["source"] for x in ded))
