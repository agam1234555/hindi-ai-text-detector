"""Zero-shot baselines (no training on our data): mean log-likelihood under Llama-3.2-1B, and
Binoculars (Hans et al., 2024) with Llama-3.2-1B as observer and Llama-3.2-3B as performer.
Note: Llama-3.2-3B is also one of our generators, which favours these baselines."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from llama_cpp import Llama
from sklearn.metrics import f1_score, roc_auc_score

from detector.attacks import ATTACKS

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--lang", choices=["hinglish", "en", "hi"], default="hinglish")
ap.add_argument("--n", type=int, default=400)
args = ap.parse_args()
S = json.load(open(Path(args.data) / ("splits_full.json" if args.lang == "hinglish" else f"splits_full_{args.lang}.json")))
OUTDIR = Path("models") if args.lang == "hinglish" else Path("models") / args.lang
from detector.attacks import LANG_ATTACKS  # noqa: E402
ATTACKS = {k: ATTACKS[k] for k in LANG_ATTACKS[args.lang]}
EXTRA = S.get("extra_attacks", {})
rng = random.Random(0)
test = S["split"]["test"][:]
rng.shuffle(test)
test = test[:args.n]
valB = S["split"]["valB"][:]
rng.shuffle(valB)
valB = valB[:200]
unseen = S["unseen"][:]
rng.shuffle(unseen)
unseen = unseen[:args.n]
M = Path(args.data) / "models"
obs = Llama(model_path=str(M / "llama3.2-1b-q8.gguf"), n_ctx=256, n_threads=4, logits_all=True, verbose=False)
per = Llama(model_path=str(M / "llama3.2-3b-q4km.gguf"), n_ctx=256, n_threads=4, logits_all=True, verbose=False)


def logits(llm, toks):
    llm.reset()
    llm.eval(toks)
    return np.array(llm.scores[:len(toks)], dtype=np.float32)


def lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def scores(text):
    toks = obs.tokenize(text.encode("utf-8"), add_bos=True)[:120]
    if len(toks) < 3:
        return 0.0, 1.0
    lo, lp = lsm(logits(obs, toks))[:-1], lsm(logits(per, toks))[:-1]
    tgt = np.array(toks[1:])
    nll = -lo[np.arange(len(tgt)), tgt].mean()          # observer log-perplexity
    xent = -(np.exp(lp) * lo).sum(-1).mean()            # cross-perplexity (performer -> observer)
    return float(-nll), float(nll / xent)               # higher LL = more AI; lower binoculars = more AI


def run(rows):
    s = np.array([scores(r["text"]) for r in rows])
    return s[:, 0], -s[:, 1]


def evaluate(y, s, thr):
    y = np.array(y)
    pred = (s >= thr).astype(int)
    return {"n": int(len(y)), "auroc": round(100 * roc_auc_score(y, s), 2),
            "macro_f1": round(100 * f1_score(y, pred, average="macro"), 2),
            "fpr_human": round(100 * float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), 2)}


def best_thr(y, s):
    cands = np.quantile(s, np.linspace(0.02, 0.98, 97))
    return max(cands, key=lambda t: f1_score(y, (s >= t).astype(int), average="macro"))


yv = [r["label"] for r in valB]
llv, bnv = run(valB)
thr = {"ll": best_thr(yv, llv), "bino": best_thr(yv, bnv)}  # threshold picked on validation data only
out = {}
yt = [r["label"] for r in test]
ll, bn = run(test)
out["Log-likelihood (zero-shot)"] = {"main": evaluate(yt, ll, thr["ll"])}
out["Binoculars (zero-shot)"] = {"main": evaluate(yt, bn, thr["bino"])}
for an, af in ATTACKS.items():
    att = [dict(r, text=af(r["text"], random.Random(i))) if r["label"] == 1 else r for i, r in enumerate(test)]
    a1, a2 = run(att)
    out["Log-likelihood (zero-shot)"].setdefault("attacks", {})[an] = evaluate(yt, a1, thr["ll"])
    out["Binoculars (zero-shot)"].setdefault("attacks", {})[an] = evaluate(yt, a2, thr["bino"])
    print(an, out["Binoculars (zero-shot)"]["attacks"][an], flush=True)
if unseen:
    yu = [r["label"] for r in unseen]
    u1, u2 = run(unseen)
    out["Log-likelihood (zero-shot)"]["unseen_gpt4"] = evaluate(yu, u1, thr["ll"])
    out["Binoculars (zero-shot)"]["unseen_gpt4"] = evaluate(yu, u2, thr["bino"])
(OUTDIR / "zeroshot.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
