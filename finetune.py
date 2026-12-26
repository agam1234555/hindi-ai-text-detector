"""Fine-tune transformer baselines (MuRIL, HingBERT) on the same splits as train.py and
evaluate them on the clean test set, the evasion edits and the unseen GPT-4 set.
CPU-only; run after train.py. Results go to models/transformers.json."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from detector.attacks import ATTACKS

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--lang", choices=["hinglish", "en", "hi"], default="hinglish")
ap.add_argument("--models", default="google/muril-base-cased,l3cube-pune/hing-bert")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--max_train", type=int, default=6000)
args = ap.parse_args()
torch.set_num_threads(4)
torch.manual_seed(0)
S = json.load(open(Path(args.data) / ("splits_full.json" if args.lang == "hinglish" else f"splits_full_{args.lang}.json")))
OUTDIR = Path("models") if args.lang == "hinglish" else Path("models") / args.lang
from detector.attacks import LANG_ATTACKS  # noqa: E402
ATTACKS = {k: ATTACKS[k] for k in LANG_ATTACKS[args.lang]}
EXTRA = S.get("extra_attacks", {})
MAXLEN = 128 if args.lang == "hi" else 64
train, test, unseen = S["split"]["train"], S["split"]["test"], S["unseen"]
random.Random(0).shuffle(train)
train = train[:args.max_train]
out_path = (OUTDIR / "transformers.json")
results = json.loads(out_path.read_text()) if out_path.exists() else {}


def metrics(y, p):
    y = np.array(y)
    pred = (p >= 0.5).astype(int)
    return {"n": int(len(y)), "macro_f1": round(100 * f1_score(y, pred, average="macro"), 2),
            "auroc": round(100 * roc_auc_score(y, p), 2),
            "fpr_human": round(100 * float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), 2)}


for name in args.models.split(","):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    X = [r["text"] for r in train]
    Y = [r["label"] for r in train]
    bs, steps = 16, int(args.epochs * len(X) / 16)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    model.train()
    idx = list(range(len(X)))
    step = 0
    while step < steps:
        random.shuffle(idx)
        for i in range(0, len(idx) - bs + 1, bs):
            b = idx[i:i + bs]
            enc = tok([X[j] for j in b], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
            loss = model(**enc, labels=torch.tensor([Y[j] for j in b])).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"{name} step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
            if step >= steps:
                break
    model.eval()

    @torch.no_grad()
    def score(texts):
        ps = []
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
            ps.append(torch.softmax(model(**enc).logits, -1)[:, 1].numpy())
        return np.concatenate(ps)

    yt = [r["label"] for r in test]
    res = {"main": metrics(yt, score([r["text"] for r in test])), "attacks": {},
           **({"unseen_gpt4": metrics([r["label"] for r in unseen], score([r["text"] for r in unseen]))} if unseen else {}),
           "train_minutes": round((time.time() - t0) / 60, 1), "n_train": len(X)}
    for an, af in ATTACKS.items():
        att = [af(r["text"], random.Random(i)) if r["label"] == 1 else r["text"] for i, r in enumerate(test)]
        res["attacks"][an] = metrics(yt, score(att))
    for an, rs in EXTRA.items():
        res["attacks"][an] = metrics([r["label"] for r in rs], score([r["text"] for r in rs]))
    label = {"google/muril-base-cased": "MuRIL (fine-tuned)", "l3cube-pune/hing-bert": "HingBERT (fine-tuned)", "roberta-base": "RoBERTa (fine-tuned)"}.get(name, name)
    results[label] = res
    out_path.write_text(json.dumps(results, indent=2))
    print(label, json.dumps(res), flush=True)
