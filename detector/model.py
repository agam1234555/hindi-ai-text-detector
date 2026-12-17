"""Detector: sentence classifier + context tagger + attack gate + conformal abstention + retrieval evidence."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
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
    """Per-sentence features from its own logit, its neighbours and the document mean.

    A light stand-in for the BiLSTM tagger in the proposal: a sentence next to AI-looking
    sentences is more likely AI, but the tagger is trained on stitched mixed documents so it
    does not simply copy the document label.
    """
    n = len(logits)
    prev = np.r_[logits[:1], logits[:-1]] if n else logits
    nxt = np.r_[logits[1:], logits[-1:]] if n else logits
    doc = np.full(n, logits.mean() if n else 0.0)
    return np.c_[logits, prev, nxt, doc]


# ---------------------------------------------------------------- attack gate
def gate_features(text: str, vocab: set[str], misspell_values: set[str]) -> np.ndarray:
    words = _WORD.findall(text)
    n = max(len(words), 1)
    oov = sum(w not in vocab for w in words) / n
    miss = sum(w in misspell_values for w in words) / n
    fw = sum(w in FUNCTION_WORDS for w in words) / n
    spaces = text.count(" ") or 1
    dbl = text.count("  ") / spaces
    danda = (text.count("।") + text.count("?") + text.count("!")) / n * 10
    return np.array([oov, miss, fw, dbl, danda], dtype=np.float64)


# ---------------------------------------------------------------- conformal
def mondrian_quantiles(cal_scores: dict[int, np.ndarray], alpha: float) -> dict[int, float]:
    """Class-conditional split-conformal thresholds on nonconformity 1 - p(true class)."""
    q = {}
    for c, s in cal_scores.items():
        n = len(s)
        k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
        q[c] = float(np.sort(s)[k - 1])
    return q


def prediction_set(p_ai: float, q: dict[int, float]) -> list[int]:
    """Labels whose nonconformity (1 - p(label)) is within that class's conformal threshold."""
    return [c for c, p in ((0, 1 - p_ai), (1, p_ai)) if 1 - p <= q[c]]


def conformal_label(p_ai: float, q: dict[int, float]) -> str:
    """Human / AI when the prediction set has one label, Uncertain when it has both.

    An empty set means neither label is unusual enough to rule out the other one, which happens when
    alpha is above the model's error rate; the more likely label is used then. This only adds labels
    to the set, so the 1 - alpha coverage guarantee still holds.
    """
    s = prediction_set(p_ai, q)
    if len(s) == 2:
        return "Uncertain"
    if len(s) == 1:
        return LABELS[s[0]]
    return LABELS[int(p_ai >= 0.5)]


@dataclass
class Detector:
    vectorizer: FeatureUnion
    clf: LogisticRegression
    tagger: LogisticRegression
    gate: LogisticRegression
    vocab: set
    misspell_values: set
    cal_scores: dict  # {"clean": {0: arr, 1: arr}, "edited": {...}}
    doc_thresholds: dict  # {"clean": t, "edited": t}
    bank_text: list
    bank_label: np.ndarray
    bank_matrix: sparse.csr_matrix | None = None
    feature_names: np.ndarray | None = None
    meta: dict = field(default_factory=dict)
    baseline: LogisticRegression | None = None  # same features, clean training only, threshold 0.5

    # ---------------- core scoring
    def sentence_logits(self, sentences: list[str]) -> tuple[np.ndarray, sparse.csr_matrix]:
        X = self.vectorizer.transform([normalize(s) for s in sentences])
        return self.clf.decision_function(X), X

    def tag(self, logits: np.ndarray) -> np.ndarray:
        return self.tagger.predict_proba(context_features(logits))[:, 1]

    def baseline_score(self, sentences: list[str]) -> float | None:
        """Document score of the clean-trained baseline (mean sentence probability)."""
        if self.baseline is None or not sentences:
            return None
        X = self.vectorizer.transform([normalize(s) for s in sentences])
        return float((1 / (1 + np.exp(-self.baseline.decision_function(X)))).mean())

    def gate_prob(self, text: str) -> float:
        return float(self.gate.predict_proba(gate_features(text, self.vocab, self.misspell_values)[None])[0, 1])

    # ---------------- evidence
    def neighbours(self, X: sparse.csr_matrix, k: int = 10):
        if self.bank_matrix is None:
            self.bank_matrix = self.vectorizer.transform([normalize(s) for s in self.bank_text]).tocsr()
            norms = np.sqrt(self.bank_matrix.multiply(self.bank_matrix).sum(1)).A1 + 1e-9
            self.bank_matrix = sparse.diags(1 / norms) @ self.bank_matrix
        xn = np.sqrt(X.multiply(X).sum(1)).A1 + 1e-9
        sims = (sparse.diags(1 / xn) @ X @ self.bank_matrix.T).toarray()
        idx = np.argsort(-sims, axis=1)[:, :k]
        return idx, np.take_along_axis(sims, idx, 1)

    def top_terms(self, x: sparse.csr_matrix, n: int = 4) -> tuple[list[str], list[str]]:
        if self.feature_names is None:
            self.feature_names = self.vectorizer.get_feature_names_out()
        row = x.tocoo()
        words = np.char.startswith(self.feature_names[row.col].astype(str), "word__")
        row = sparse.coo_matrix((row.data[words], (row.row[words], row.col[words])), shape=row.shape)
        contrib = row.data * self.clf.coef_[0, row.col]
        order = np.argsort(contrib)
        ai = [self.feature_names[row.col[i]].split("__", 1)[1] for i in order[::-1][:n] if contrib[i] > 0]
        hu = [self.feature_names[row.col[i]].split("__", 1)[1] for i in order[:n] if contrib[i] < 0]
        return ai, hu

    # ---------------- full analysis
    def analyze(self, text: str, alpha: float = 0.1, k: int = 10) -> dict:
        sentences = split_sentences(text)
        if not sentences:
            return {"sentences": [], "summary": {}}
        prof = script_profile(text)
        logits, X = self.sentence_logits(sentences)
        p = self.tag(logits)
        g = self.gate_prob(text)
        regime = "edited" if g >= 0.5 else "clean"
        q = mondrian_quantiles(self.cal_scores[regime], alpha)
        idx, sims = self.neighbours(X, k)
        rows = []
        for i, s in enumerate(sentences):
            sp = script_profile(s)
            label = conformal_label(p[i], q)
            note = None
            if sp["devanagari"] < 0.5:
                label, note = "Uncertain", "Mostly Roman script: outside the training data (Devanagari only)."
            nb = idx[i]
            ai_terms, hu_terms = self.top_terms(X[i])
            rows.append({
                "sentence": s, "p_ai": float(p[i]), "label": label, "note": note,
                "neighbours_ai": int(self.bank_label[nb].sum()), "k": k,
                "examples": [(self.bank_text[j], LABELS[int(self.bank_label[j])], float(sims[i, r]))
                             for r, j in enumerate(nb[:3])],
                "ai_terms": ai_terms, "human_terms": hu_terms,
            })
        doc_score = float(p.mean())
        base = self.baseline_score(sentences)
        labels = [r["label"] for r in rows]
        return {
            "sentences": rows,
            "summary": {
                "n": len(rows), "ai": labels.count("AI"), "human": labels.count("Human"),
                "uncertain": labels.count("Uncertain"), "doc_score": doc_score,
                "doc_label": "AI" if doc_score >= self.doc_thresholds[regime] else "Human",
                "edit_prob": g, "regime": regime, "alpha": alpha, "script": prof,
                "baseline_score": base, "baseline_label": None if base is None else ("AI" if base >= 0.5 else "Human"),
                "thresholds": {"human_if_p_ai_at_most": q[0], "ai_if_p_ai_at_least": 1 - q[1]},
            },
        }
