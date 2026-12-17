"""Train, calibrate and evaluate the demo detector on IndicDetect Hindi.

Usage:
    git clone --depth 1 https://github.com/NLP2CT/IndicDetect
    python train.py --indicdetect IndicDetect --out models
"""
import argparse
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from detector.attacks import Attacker
from detector.model import (Detector, context_features, conformal_label, gate_features,
                            make_vectorizer, mondrian_quantiles)
from detector.text import normalize, split_sentences

ATTACK_SETS = {
    "Paraphrase (back-translation)": "Paraphase_Attacks",
    "Perturbation": "Petrubation_Attacks",
    "Whitespace": "White_Space_Attacks",
    "Insert paragraph": "Insert_Paragraph_Attacks",
    "Alternative spelling": "Alternative_Spelling_Attacks",
    "Misspelling": "Misspelling_Attacks",
    "Synonym swap": "Synonym_Swap_Attacks",
}


def load(path):
    return [(d["text"], int(d["label"] == "LLM"), d.get("domain", "")) for d in json.load(open(path, encoding="utf-8"))]


def sents(docs):
    S, Y = [], []
    for text, y, _ in docs:
        ss = split_sentences(text)
        S += ss
        Y += [y] * len(ss)
    return S, np.array(Y)


def stitch(docs, rng, n_docs):
    """D1-style mixed documents: a human document with a contiguous block of AI sentences swapped in."""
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


def macro_f1_best(scores, y, tol=0.002):
    """Midpoint of all thresholds whose macro-F1 is within tol of the best (widest-margin choice)."""
    grid = np.linspace(0.05, 0.95, 181)
    f = np.array([f1_score(y, scores >= t, average="macro") for t in grid])
    ok = grid[f >= f.max() - tol]
    return float(f.max()), float((ok.min() + ok.max()) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indicdetect", required=True)
    ap.add_argument("--out", default="models")
    ap.add_argument("--eval-docs", type=int, default=2000, help="test documents sampled per test set")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    root = Path(a.indicdetect)
    task = root / "Benchmark_Data/Task_Data"
    atk = Attacker(root, seed=a.seed)
    t0 = time.time()

    # ---------------- data
    train_docs = load(task / "In_Distribution/Hindi/Train.json")
    rng.shuffle(train_docs)
    n_val = int(0.2 * len(train_docs))
    val_docs, fit_docs = train_docs[:n_val], train_docs[n_val:]
    valA, valB = val_docs[: n_val // 2], val_docs[n_val // 2:]
    aug_docs = [(atk.random_attack(t)[0], y, d) for t, y, d in fit_docs]
    print(f"fit docs {len(fit_docs)}, val {len(val_docs)}")

    S_clean, Y_clean = sents(fit_docs)
    S_aug, Y_aug = sents(aug_docs)
    S_all = S_clean + S_aug
    Y_all = np.r_[Y_clean, Y_aug]
    print(f"sentences clean {len(S_clean)}, augmented {len(S_aug)}")

    vec = make_vectorizer()
    X_all = vec.fit_transform([normalize(s) for s in S_all])
    X_clean = X_all[: len(S_clean)]
    print(f"features {X_all.shape[1]}  ({time.time()-t0:.0f}s)")

    base = LogisticRegression(C=2.0, solver="liblinear", class_weight="balanced", max_iter=200).fit(X_clean, Y_clean)
    clf = LogisticRegression(C=2.0, solver="liblinear", class_weight="balanced", max_iter=200).fit(X_all, Y_all)
    print(f"classifiers trained ({time.time()-t0:.0f}s)")

    # ---------------- tagger + gate on valA
    def doc_logits(model, sentences):
        return model.decision_function(vec.transform([normalize(s) for s in sentences]))

    mixA = stitch(valA, rng, 1200)
    mixA += [([atk.random_attack(s)[0] for s in ss], y) for ss, y in stitch(valA, rng, 1200)]
    F, T = [], []
    for ss, y in mixA:
        F.append(context_features(doc_logits(clf, ss)))
        T += y
    tagger = LogisticRegression(C=1.0, max_iter=500).fit(np.vstack(F), np.array(T))
    print("tagger coef [self, prev, next, doc]:", np.round(tagger.coef_[0], 3))

    vocab_counts = {}
    for s in S_clean:
        for w in s.split():
            vocab_counts[w] = vocab_counts.get(w, 0) + 1
    vocab = {w for w, c in vocab_counts.items() if c >= 2}
    misspell_values = {v for k, v in atk.misspell.items() if v != k and v not in atk.misspell}
    G, GY = [], []
    for t, _, _ in valA:
        G.append(gate_features(t, vocab, misspell_values)); GY.append(0)
        G.append(gate_features(atk.random_attack(t)[0], vocab, misspell_values)); GY.append(1)
    gate = LogisticRegression(C=10.0, max_iter=1000).fit(np.array(G), np.array(GY))
    print(f"gate train acc {gate.score(np.array(G), np.array(GY)):.3f}")

    # ---------------- conformal calibration + doc thresholds on valB
    def tag_doc(ss):
        return tagger.predict_proba(context_features(doc_logits(clf, ss)))[:, 1]

    cal, doc_thr = {}, {}
    for regime in ("clean", "edited"):
        mix = stitch(valB, rng, 1500)
        if regime == "edited":
            mix = [([atk.random_attack(s)[0] for s in ss], y) for ss, y in mix]
        P = np.concatenate([tag_doc(ss) for ss, _ in mix])
        Yb = np.concatenate([y for _, y in mix])
        cal[regime] = {0: (P[Yb == 0]).astype(np.float32), 1: (1 - P[Yb == 1]).astype(np.float32)}
        docs = valB if regime == "clean" else [(atk.random_attack(t)[0], y, d) for t, y, d in valB]
        ds = np.array([tag_doc(split_sentences(t)).mean() for t, _, _ in docs])
        dy = np.array([y for _, y, _ in docs])
        f, thr = macro_f1_best(ds, dy)
        doc_thr[regime] = thr
        print(f"{regime}: doc threshold {thr:.3f} (val macro-F1 {f:.3f})")

    # ---------------- evidence bank
    idx0 = [i for i in range(len(S_all)) if Y_all[i] == 0]
    idx1 = [i for i in range(len(S_all)) if Y_all[i] == 1]
    rng.shuffle(idx0); rng.shuffle(idx1)
    bank_idx = idx0[:7500] + idx1[:7500]
    det = Detector(vec, clf, tagger, gate, vocab, misspell_values, cal, doc_thr,
                   [S_all[i] for i in bank_idx], Y_all[bank_idx].astype(np.int8),
                   meta={"trained_on": "IndicDetect Hindi In_Distribution/Train.json (80%)",
                         "seed": a.seed})

    # ---------------- evaluation on the official test files
    results = {"doc_level": {}, "sentence_level": {}}
    test_sets = {"Clean (no attack)": task / "In_Distribution/Hindi/Test.json"}
    test_sets.update({k: task / "Adverisal_Attacks/Hindi" / v / "Test.json" for k, v in ATTACK_SETS.items()})
    for name, path in test_sets.items():
        docs = load(path)
        rs = random.Random(a.seed)
        docs = rs.sample(docs, min(a.eval_docs, len(docs)))
        y = np.array([d[1] for d in docs])
        b_scores, f_scores, f_pred, fired = [], [], [], 0
        for text, _, _ in docs:
            ss = split_sentences(text)
            lb = doc_logits(base, ss)
            b_scores.append(float((1 / (1 + np.exp(-lb))).mean()))
            sc = float(tag_doc(ss).mean())
            g = gate.predict_proba(gate_features(text, vocab, misspell_values)[None])[0, 1]
            regime = "edited" if g >= 0.5 else "clean"
            fired += regime == "edited"
            f_scores.append(sc)
            f_pred.append(sc >= doc_thr[regime])
        b_scores, f_scores = np.array(b_scores), np.array(f_scores)
        results["doc_level"][name] = {
            "n_docs": len(docs),
            "baseline_auroc": round(100 * roc_auc_score(y, b_scores), 2),
            "baseline_macro_f1": round(100 * f1_score(y, b_scores >= 0.5, average="macro"), 2),
            "ours_auroc": round(100 * roc_auc_score(y, f_scores), 2),
            "ours_macro_f1": round(100 * f1_score(y, np.array(f_pred), average="macro"), 2),
            "gate_fired": round(fired / len(docs), 3),
        }
        print(name, results["doc_level"][name], f"({time.time()-t0:.0f}s)")

    for name in ("Clean (no attack)", "Misspelling", "Synonym swap"):
        docs = load(test_sets[name])
        mix = stitch(docs, random.Random(a.seed + 1), 600)
        P, Yt, L = [], [], []
        for ss, y in mix:
            text = " ".join(ss)
            g = gate.predict_proba(gate_features(text, vocab, misspell_values)[None])[0, 1]
            q = mondrian_quantiles(cal["edited" if g >= 0.5 else "clean"], 0.1)
            p = tag_doc(ss)
            P += list(p); Yt += y; L += [conformal_label(pi, q) for pi in p]
        P, Yt, L = np.array(P), np.array(Yt), np.array(L)
        dec = L != "Uncertain"
        pred = (L[dec] == "AI").astype(int)
        results["sentence_level"][name] = {
            "n_sentences": int(len(Yt)),
            "forced_macro_f1": round(100 * f1_score(Yt, P >= 0.5, average="macro"), 2),
            "sentence_auroc": round(100 * roc_auc_score(Yt, P), 2),
            "uncertain_rate": round(float(1 - dec.mean()), 3),
            "accuracy_on_decided": round(float((pred == Yt[dec]).mean()), 3),
            "false_ai_rate_on_human": round(float(((L == "AI") & (Yt == 0)).sum() / max((Yt == 0).sum(), 1)), 3),
        }
        print("sentence-level", name, results["sentence_level"][name])

    results["notes"] = ("Baseline = same char/word n-gram logistic regression trained on clean text only, "
                        "threshold 0.5. Ours = attack-aware training + context tagger + attack gate with "
                        "per-regime thresholds. Sentence-level uses stitched mixed documents (D1-style) "
                        "built from the official test files, conformal alpha = 0.1.")
    det.meta["results"] = results
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(det, out / "detector.joblib", compress=3)
    (out / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
    print(f"saved to {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
