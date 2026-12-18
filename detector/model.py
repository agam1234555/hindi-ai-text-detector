"""Detector: sentence classifier + context tagger + attack gate + risk-controlled abstention
+ out-of-distribution check + retrieval evidence."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.stats import binom
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from .attacks import FUNCTION_WORDS
from .text import normalize, script_profile, split_sentences

_WORD = re.compile(r"[\u0900-\u097F]+")
LABELS = ("Human", "AI")


def make_vectorizer(max_char: int = 200_000, max_word: int = 100_000) -> FeatureUnion:
    return FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                                 max_features=max_char, sublinear_tf=True, dtype=np.float32)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, token_pattern=r"\S+",
                                 max_features=max_word, sublinear_tf=True, dtype=np.float32)),
    ])


# ---------------------------------------------------------------- context tagger
def context_features(logits: np.ndarray) -> np.ndarray:
    """Per-sentence features: own logit, previous and next sentence logits, document mean.

    A light stand-in for the BiLSTM tagger in the proposal. It is trained on stitched mixed
    documents, so it learns to find AI sentences inside human text rather than copy the
    document label.
    """
    n = len(logits)
    prev = np.r_[logits[:1], logits[:-1]] if n else logits
    nxt = np.r_[logits[1:], logits[-1:]] if n else logits
    doc = np.full(n, logits.mean() if n else 0.0)
    return np.c_[logits, prev, nxt, doc]


# ---------------------------------------------------------------- attack gate
def gate_features(text: str, vocab: set, misspell_values: set) -> np.ndarray:
    words = _WORD.findall(text)
    n = max(len(words), 1)
    oov = sum(w not in vocab for w in words) / n
    miss = sum(w in misspell_values for w in words) / n
    fw = sum(w in FUNCTION_WORDS for w in words) / n
    spaces = text.count(" ") or 1
    dbl = text.count("  ") / spaces
    danda = (text.count("।") + text.count("?") + text.count("!")) / n * 10
    return np.array([oov, miss, fw, dbl, danda], dtype=np.float64)


# ---------------------------------------------------------------- risk-controlled abstention
def selective_threshold(p: np.ndarray, y: np.ndarray, alpha: float, delta: float = 0.1) -> float:
    """Confidence threshold tau with P(error rate on decided sentences <= alpha) >= 1 - delta.

    Learn-then-Test (Angelopoulos et al., 2021) with fixed-sequence testing: candidate thresholds
    are tested from the most cautious downwards; each null "risk > alpha" is rejected with an
    exact binomial p-value, and the search stops at the first threshold that cannot be certified.
    A sentence is labelled only if max(p, 1 - p) >= tau, otherwise it is Uncertain.
    """
    conf = np.maximum(p, 1 - p)
    wrong = (p >= 0.5).astype(int) != y
    order = np.argsort(-conf)
    conf, wrong = conf[order], wrong[order]
    cum_wrong = np.cumsum(wrong)
    tau = 1.0 + 1e-9  # abstain on everything if nothing can be certified
    for t in np.linspace(0.999, 0.5, 200):
        n = int(np.searchsorted(-conf, -t, side="right"))  # number with conf >= t
        if n == 0:
            continue
        k = int(cum_wrong[n - 1])
        if binom.cdf(k, n, alpha) <= delta:
            tau = t
        else:
            break
    return float(tau)


def selective_label(p_ai: float, tau: float) -> str:
    return ("AI" if p_ai >= 0.5 else "Human") if max(p_ai, 1 - p_ai) >= tau else "Uncertain"


@dataclass
class Detector:
    vectorizer: FeatureUnion
    clf: LogisticRegression
    tagger: LogisticRegression
    gate: LogisticRegression
    vocab: set
    misspell_values: set
    cal: dict  # {"clean": (p, y), "edited": (p, y)} from held-out stitched documents
    doc_thresholds: dict  # {"clean": t, "edited": t}
    bank_text: list
    bank_label: np.ndarray
    ood_sim: float = 0.0  # top-1 evidence similarity below this = unfamiliar text
    baseline: LogisticRegression | None = None
    attack_dicts: dict | None = None
    bank_matrix: sparse.csr_matrix | None = None
    feature_names: tuple | None = None
    meta: dict = field(default_factory=dict)

    # ---------------- core scoring
    def sentence_logits(self, sentences: list[str], model=None):
        X = self.vectorizer.transform([normalize(s) for s in sentences])
        return (model or self.clf).decision_function(X), X

    def tag(self, logits: np.ndarray) -> np.ndarray:
        return self.tagger.predict_proba(context_features(logits))[:, 1]

    def gate_prob(self, text: str) -> float:
        return float(self.gate.predict_proba(gate_features(text, self.vocab, self.misspell_values)[None])[0, 1])

    def tau(self, regime: str, alpha: float) -> float:
        key = (regime, round(alpha, 4))
        cache = self.__dict__.setdefault("_tau_cache", {})
        if key not in cache:
            p, y = self.cal[regime]
            cache[key] = selective_threshold(np.asarray(p, float), np.asarray(y), alpha)
        return cache[key]

    # ---------------- evidence
    def _bank(self):
        if self.bank_matrix is None:
            m = self.vectorizer.transform([normalize(s) for s in self.bank_text]).tocsr()
            norms = np.sqrt(m.multiply(m).sum(1)).A1 + 1e-9
            self.bank_matrix = (sparse.diags(1 / norms) @ m).tocsr()
        return self.bank_matrix

    def neighbours(self, X: sparse.csr_matrix, k: int = 10):
        bank = self._bank()
        xn = np.sqrt(X.multiply(X).sum(1)).A1 + 1e-9
        sims = (sparse.diags(1 / xn) @ X @ bank.T).toarray()
        idx = np.argsort(-sims, axis=1)[:, :k]
        return idx, np.take_along_axis(sims, idx, 1)

    def top_terms(self, x: sparse.csr_matrix, n: int = 4):
        """Word n-grams with the largest positive / negative contribution (tf-idf value x weight)."""
        if self.feature_names is None:
            char_vec = self.vectorizer.transformer_list[0][1]
            word_vec = self.vectorizer.transformer_list[1][1]
            self.feature_names = (len(char_vec.vocabulary_), list(word_vec.get_feature_names_out()))
        offset, words = self.feature_names
        row = x.tocoo()
        keep = row.col >= offset
        cols, vals = row.col[keep], row.data[keep]
        contrib = vals * self.clf.coef_[0, cols]
        order = np.argsort(contrib)
        ai = [words[cols[i] - offset] for i in order[::-1][:n] if contrib[i] > 0]
        hu = [words[cols[i] - offset] for i in order[:n] if contrib[i] < 0]
        return ai, hu

    # ---------------- full analysis
    def analyze(self, text: str, alpha: float = 0.02, k: int = 10, use_baseline: bool = False) -> dict:
        sentences = split_sentences(text)
        if not sentences:
            return {"sentences": [], "summary": {}}
        prof = script_profile(text)
        if use_baseline and self.baseline is not None:
            logits, X = self.sentence_logits(sentences, self.baseline)
            p = 1 / (1 + np.exp(-logits))
            g, regime, tau = 0.0, "clean", 0.5
        else:
            logits, X = self.sentence_logits(sentences)
            p = self.tag(logits)
            g = self.gate_prob(text)
            regime = "edited" if g >= 0.5 else "clean"
            tau = self.tau(regime, alpha)
        idx, sims = self.neighbours(X, k)
        rows = []
        for i, s in enumerate(sentences):
            label = selective_label(p[i], tau) if not use_baseline else ("AI" if p[i] >= 0.5 else "Human")
            note = None
            if script_profile(s)["devanagari"] < 0.5:
                label, note = "Uncertain", "Mostly Roman script: outside the training data (Devanagari only)."
            elif not use_baseline and sims[i, 0] < self.ood_sim:
                label, note = "Uncertain", ("Unfamiliar style: no close match among known sentences "
                                            f"(top similarity {sims[i, 0]:.2f} < {self.ood_sim:.2f}).")
            nb = idx[i]
            ai_terms, hu_terms = self.top_terms(X[i])
            rows.append({
                "sentence": s, "p_ai": float(p[i]), "label": label, "note": note,
                "neighbours_ai": int(self.bank_label[nb].sum()), "k": k, "top_sim": float(sims[i, 0]),
                "examples": [(self.bank_text[j], LABELS[int(self.bank_label[j])], float(sims[i, r]))
                             for r, j in enumerate(nb[:3])],
                "ai_terms": ai_terms, "human_terms": hu_terms,
            })
        doc_score = float(p.mean())
        labels = [r["label"] for r in rows]
        thr = 0.5 if use_baseline else self.doc_thresholds[regime]
        return {
            "sentences": rows,
            "summary": {
                "n": len(rows), "ai": labels.count("AI"), "human": labels.count("Human"),
                "uncertain": labels.count("Uncertain"), "doc_score": doc_score,
                "doc_label": "AI" if doc_score >= thr else "Human", "tau": tau,
                "edit_prob": g, "regime": regime, "alpha": alpha, "script": prof,
                "unfamiliar": sum(1 for r in rows if r["note"] and r["note"].startswith("Unfamiliar")),
            },
        }
