"""Training and evaluation pipeline shared by train.py and experiments.py."""
from __future__ import annotations

import json
import random

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from .attacks import Attacker
from .model import (Detector, context_features, gate_features, make_vectorizer, selective_label)
from .text import normalize, split_sentences


def load(path):
    data = json.load(open(path, encoding="utf-8"))
    return [(d["text"], int(str(d["label"]).lower() == "llm"), d.get("domain", d.get("Domain", "")))
            for d in data if isinstance(d, dict)]


def sents(docs):
    S, Y = [], []
    for text, y, _ in docs:
        ss = split_sentences(text)
        S += ss
        Y += [y] * len(ss)
    return S, np.array(Y)


def stitch(docs, rng, n_docs):
    """D1-style mixed documents: a human document with a contiguous block of AI sentences swapped in
    (15% pure human, 15% pure AI)."""
    hum = [d for d in docs if d[1] == 0]
    ai = [d for d in docs if d[1] == 1]
    out = []
    for _ in range(n_docs):
        h = split_sentences(rng.choice(hum)[0])
        a = split_sentences(rng.choice(ai)[0])
        if len(h) < 4 or len(a) < 2:
            continue
        kind = rng.random()
        if kind < 0.15:
            out.append((h, [0] * len(h)))
        elif kind < 0.30:
            out.append((a, [1] * len(a)))
        else:
            blk = rng.randint(1, max(1, min(len(a), len(h) // 2 + 1)))
            start = rng.randint(0, len(h) - 1)
            s = h[:start] + a[:blk] + h[start + blk:]
            y = [0] * start + [1] * blk + [0] * len(h[start + blk:])
            out.append((s, y))
    return out


def best_threshold(scores, y, tol=0.002):
    """Midpoint of all thresholds whose macro-F1 is within tol of the best (widest-margin choice)."""
    grid = np.linspace(0.05, 0.95, 181)
    f = np.array([f1_score(y, scores >= t, average="macro") for t in grid])
    ok = grid[f >= f.max() - tol]
    return float(f.max()), float((ok.min() + ok.max()) / 2)


def build(train_docs, atk: Attacker, seed=13, with_baseline=True, log=print, bank_size=15000):
    rng = random.Random(seed)
    docs = list(train_docs)
    rng.shuffle(docs)
    n_val = int(0.2 * len(docs))
    val, fit = docs[:n_val], docs[n_val:]
    valA, valB = val[: n_val // 2], val[n_val // 2:]
    aug = [(atk.random_attack(t)[0], y, d) for t, y, d in fit]
    S_clean, Y_clean = sents(fit)
    S_aug, Y_aug = sents(aug)
    S_all, Y_all = S_clean + S_aug, np.r_[Y_clean, Y_aug]
    vec = make_vectorizer()
    X_all = vec.fit_transform([normalize(s) for s in S_all])
    lr = dict(C=2.0, solver="liblinear", class_weight="balanced", max_iter=200)
    clf = LogisticRegression(**lr).fit(X_all, Y_all)
    base = LogisticRegression(**lr).fit(X_all[: len(S_clean)], Y_clean) if with_baseline else None
    log(f"  fitted on {len(S_clean)} clean + {len(S_aug)} attacked sentences, {X_all.shape[1]} features")

    def logits(model, ss):
        return model.decision_function(vec.transform([normalize(s) for s in ss]))

    # tagger on stitched clean + attacked documents from valA
    mix = stitch(valA, rng, 1200)
    mix += [([atk.random_attack(s)[0] for s in ss], y) for ss, y in stitch(valA, rng, 1200)]
    F = np.vstack([context_features(logits(clf, ss)) for ss, _ in mix])
    T = np.concatenate([y for _, y in mix])
    tagger = LogisticRegression(C=1.0, max_iter=500).fit(F, T)

    # attack gate on valA
    counts = {}
    for s in S_clean:
        for w in s.split():
            counts[w] = counts.get(w, 0) + 1
    vocab = {w for w, c in counts.items() if c >= 2}
    mv = {v for k, v in atk.misspell.items() if v != k and v not in atk.misspell}
    G, GY = [], []
    for t, _, _ in valA:
        G += [gate_features(t, vocab, mv), gate_features(atk.random_attack(t)[0], vocab, mv)]
        GY += [0, 1]
    gate = LogisticRegression(C=10.0, max_iter=1000).fit(np.array(G), np.array(GY))

    def tag_doc(ss):
        return tagger.predict_proba(context_features(logits(clf, ss)))[:, 1]

    # calibration (risk control) + document thresholds on valB
    cal, doc_thr = {}, {}
    for regime in ("clean", "edited"):
        m = stitch(valB, rng, 1500)
        if regime == "edited":
            m = [([atk.random_attack(s)[0] for s in ss], y) for ss, y in m]
        P = np.concatenate([tag_doc(ss) for ss, _ in m]).astype(np.float32)
        Yb = np.concatenate([y for _, y in m]).astype(np.int8)
        cal[regime] = (P, Yb)
        dd = valB if regime == "clean" else [(atk.random_attack(t)[0], y, d) for t, y, d in valB]
        ds = np.array([tag_doc(split_sentences(t)).mean() for t, _, _ in dd])
        _, doc_thr[regime] = best_threshold(ds, np.array([y for _, y, _ in dd]))

    idx0 = [i for i in range(len(S_all)) if Y_all[i] == 0]
    idx1 = [i for i in range(len(S_all)) if Y_all[i] == 1]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    bank_idx = idx0[: bank_size // 2] + idx1[: bank_size // 2]
    det = Detector(vec, clf, tagger, gate, vocab, mv, cal, doc_thr,
                   [S_all[i] for i in bank_idx], Y_all[bank_idx].astype(np.int8), baseline=base)

    # unfamiliar-text threshold: 2nd percentile of top-1 similarity for held-out in-distribution sentences
    vs, _ = sents(valB)
    vs = random.Random(seed).sample(vs, min(4000, len(vs)))
    _, sims = det.neighbours(vec.transform([normalize(s) for s in vs]), 1)
    det.ood_sim = float(np.percentile(sims[:, 0], 2))
    det.bank_matrix = None
    log(f"  doc thresholds {doc_thr}, unfamiliar-text similarity cut {det.ood_sim:.3f}")
    return det


# ---------------------------------------------------------------- evaluation helpers
def doc_scores(det: Detector, docs, variant: str):
    """variant: baseline | augmented | tagger | full. Returns (scores, decisions, gate_fired)."""
    scores, pred, fired = [], [], 0
    for text, _, _ in docs:
        ss = split_sentences(text)
        if variant == "baseline":
            lg, _ = det.sentence_logits(ss, det.baseline)
            s = float((1 / (1 + np.exp(-lg))).mean()); scores.append(s); pred.append(s >= 0.5)
        elif variant == "augmented":
            lg, _ = det.sentence_logits(ss)
            s = float((1 / (1 + np.exp(-lg))).mean()); scores.append(s); pred.append(s >= 0.5)
        else:
            lg, _ = det.sentence_logits(ss)
            s = float(det.tag(lg).mean()); scores.append(s)
            if variant == "tagger":
                pred.append(s >= 0.5)
            else:
                regime = "edited" if det.gate_prob(text) >= 0.5 else "clean"
                fired += regime == "edited"
                pred.append(s >= det.doc_thresholds[regime])
    return np.array(scores), np.array(pred, dtype=int), fired / max(len(docs), 1)


def doc_metrics(det, docs, variant):
    y = np.array([d[1] for d in docs])
    s, p, fired = doc_scores(det, docs, variant)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"auroc": round(100 * roc_auc_score(y, s), 2), "macro_f1": round(100 * f1_score(y, p, average="macro"), 2),
            "false_ai_on_human": round(fp / max(tn + fp, 1), 4), "missed_ai": round(fn / max(fn + tp, 1), 4),
            "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]], "gate_fired": round(fired, 3), "n": len(docs)}


def sentence_eval(det, mixed, alphas=(0.01, 0.02, 0.05, 0.1, 0.15, 0.2)):
    P_base, P_aug, P_tag, Y, regimes = [], [], [], [], []
    for ss, y in mixed:
        lb, _ = det.sentence_logits(ss, det.baseline)
        la, _ = det.sentence_logits(ss)
        P_base += list(1 / (1 + np.exp(-lb)))
        P_aug += list(1 / (1 + np.exp(-la)))
        P_tag += list(det.tag(la))
        Y += y
        r = "edited" if det.gate_prob(" ".join(ss)) >= 0.5 else "clean"
        regimes += [r] * len(ss)
    P_base, P_aug, P_tag, Y = map(np.array, (P_base, P_aug, P_tag, Y))
    out = {"n_sentences": int(len(Y)),
           "forced_f1": {"baseline": round(100 * f1_score(Y, P_base >= .5, average="macro"), 2),
                         "augmented": round(100 * f1_score(Y, P_aug >= .5, average="macro"), 2),
                         "tagger": round(100 * f1_score(Y, P_tag >= .5, average="macro"), 2)},
           "auroc": {"baseline": round(100 * roc_auc_score(Y, P_base), 2),
                     "augmented": round(100 * roc_auc_score(Y, P_aug), 2),
                     "tagger": round(100 * roc_auc_score(Y, P_tag), 2)},
           "selective": {}}
    for a in alphas:
        L = np.array([selective_label(p, det.tau(r, a)) for p, r in zip(P_tag, regimes)])
        dec = L != "Uncertain"
        err = float(((L[dec] == "AI").astype(int) != Y[dec]).mean()) if dec.any() else 0.0
        out["selective"][str(a)] = {"coverage": round(float(dec.mean()), 4), "error_on_decided": round(err, 4),
                                    "false_ai_on_human": round(float(((L == "AI") & (Y == 0)).sum() / max((Y == 0).sum(), 1)), 4)}
    return out
