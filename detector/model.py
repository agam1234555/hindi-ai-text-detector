"""HinglishGuard detector: a character + word n-gram model fused with code-mixing and
writing-style features, with risk-controlled abstention ("Uncertain")."""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.stats import binom
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .codemix import FEATURE_LABELS, FEATURE_NAMES, LangID, feature_matrix, style_features
from .text import clean, is_devanagari, split_sentences, words

CHAR_BITS, WORD_BITS = 20, 19


def lower_analyzer_char():
    return HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=2 ** CHAR_BITS,
                             alternate_sign=False, norm=None, lowercase=True)


def lower_analyzer_word():
    return HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=2 ** WORD_BITS,
                             alternate_sign=False, norm=None, lowercase=True, token_pattern=r"(?u)\b\w+\b")


@dataclass
class NgramModel:
    """TF-IDF over hashed character (2-5) and word (1-2) n-grams, logistic regression.
    Hashing keeps memory small enough for a free 512 MB server."""
    use_char: bool = True
    use_word: bool = True
    C: float = 4.0
    hv_char: HashingVectorizer = field(default_factory=lower_analyzer_char)
    hv_word: HashingVectorizer = field(default_factory=lower_analyzer_word)
    tf_char: TfidfTransformer = None
    tf_word: TfidfTransformer = None
    clf: LogisticRegression = None

    def _blocks(self, texts, fit=False):
        blocks = []
        if self.use_char:
            X = self.hv_char.transform(texts)
            if fit:
                self.tf_char = TfidfTransformer(sublinear_tf=True).fit(X)
            blocks.append(self.tf_char.transform(X))
        if self.use_word:
            X = self.hv_word.transform(texts)
            if fit:
                self.tf_word = TfidfTransformer(sublinear_tf=True).fit(X)
            blocks.append(self.tf_word.transform(X))
        return sparse.hstack(blocks).tocsr()

    def fit(self, texts, y):
        X = self._blocks(texts, fit=True)
        self.clf = LogisticRegression(C=self.C, solver="liblinear", class_weight="balanced", max_iter=500)
        self.clf.fit(X, y)
        return self

    def logit(self, texts):
        return self.clf.decision_function(self._blocks(texts))

    def word_contributions(self, text):
        """Contribution of each word to the AI score: the n-grams that occur inside the word
        (character n-grams and the word unigram), weighted by the model's coefficients."""
        ws = words(text)
        if not ws:
            return []
        X = self._blocks(ws)
        contrib = X @ self.clf.coef_.ravel()
        return list(zip(ws, contrib.tolist()))


@dataclass
class Detector:
    lid: LangID
    ngram: NgramModel
    scaler: StandardScaler
    style_clf: LogisticRegression
    fusion: LogisticRegression
    cal: dict              # {"p": calibration AI-probabilities, "y": labels}
    human_feature_mean: np.ndarray
    human_feature_std: np.ndarray
    meta: dict = field(default_factory=dict)
    _tau_cache: dict = field(default_factory=dict, repr=False)

    # ---- scoring -----------------------------------------------------------------
    def fused_inputs(self, texts, feats=None):
        if feats is None:
            feats = feature_matrix(texts, self.lid)
        z = self.scaler.transform(feats)
        a = self.ngram.logit(texts)
        b = self.style_clf.decision_function(z)
        return np.column_stack([a, b, z]), a, b

    def proba(self, texts, feats=None):
        F, _, _ = self.fused_inputs(texts, feats)
        return self.fusion.predict_proba(F)[:, 1]

    # ---- abstention ----------------------------------------------------------------
    def tau(self, alpha=0.1, delta=0.1):
        key = (round(alpha, 4), delta)
        if key not in self._tau_cache:
            self._tau_cache[key] = selective_threshold(np.asarray(self.cal["p"]), np.asarray(self.cal["y"]), alpha, delta)
        return self._tau_cache[key]

    def label(self, p, alpha=0.1):
        t = self.tau(alpha)
        conf = max(p, 1 - p)
        if conf < t:
            return "Uncertain"
        return "AI" if p >= 0.5 else "Human"

    def _warnings(self, deva, n_words, hindi_share):
        lang = self.meta.get("lang", "hinglish")
        w = []
        if n_words < 6:
            w.append("Very short text: fewer than 6 words gives the model little to go on.")
        if lang == "hinglish" and deva > 0.3:
            w.append("This text is mostly in Devanagari script; the Hindi model fits it better.")
        if lang == "hinglish" and n_words >= 6 and hindi_share < 0.2:
            w.append("Very little Hindi detected: this looks like plain English; the English model fits it better.")
        if lang == "en" and (deva > 0.3 or (n_words >= 6 and hindi_share >= 0.3)):
            w.append("This text has a lot of Hindi in it; the Hinglish or Hindi model fits it better.")
        if lang == "hi" and deva < 0.5:
            w.append("This text is mostly in English letters; the Hinglish or English model fits it better.")
        return w

    # ---- many texts at once ----------------------------------------------------------
    def classify_many(self, texts, alpha=0.1):
        """Whole-text result for each text, scored as one matrix. Same numbers as analyze(), without the
        per-sentence and per-word detail. A text with nothing left after cleaning gives None."""
        out = [None] * len(texts)
        kept = [(i, c) for i, c in enumerate(map(clean, texts)) if c]
        if not kept:
            return out
        cleaned = [c for _, c in kept]
        styled = [style_features(c, self.lid) for c in cleaned]
        feats = np.array([[f[k] for k in FEATURE_NAMES] for f, _ in styled], dtype=np.float32)
        for (i, c), (f, tags), p in zip(kept, styled, self.proba(cleaned, feats)):
            p = float(p)
            out[i] = {"verdict": self.label(p, alpha), "p_ai": round(p, 4), "cmi": round(f["cmi"] * 100, 1),
                      "hindi_share": round(f["hindi_share"], 3),
                      "warnings": self._warnings(is_devanagari(c), len(tags), f["hindi_share"])}
        return out

    # ---- full analysis for the app -------------------------------------------------
    def analyze(self, text, alpha=0.1):
        raw = text
        text = clean(text)
        if not text:
            return {"error": "Please enter some text."}
        deva = is_devanagari(text)
        sents = split_sentences(text)
        feats = feature_matrix(sents, self.lid)
        p_sent = self.proba(sents, feats)
        doc_feats = feature_matrix([text], self.lid)
        p_doc = float(self.proba([text], doc_feats)[0])
        tau = self.tau(alpha)

        rows = []
        for s, p, f in zip(sents, p_sent, feats):
            contrib = self.ngram.word_contributions(s)
            tags = self.lid.tag([w for w, _ in contrib]) if contrib else []
            rows.append({
                "text": s, "p_ai": round(float(p), 4), "label": self.label(float(p), alpha),
                "words": [{"w": w, "c": round(c, 3), "lang": t} for (w, c), t in zip(contrib, tags)],
            })
        n_words = [max(len(r["words"]), 1) for r in rows]
        ai_words = sum(n for n, r in zip(n_words, rows) if r["label"] == "AI")
        hu_words = sum(n for n, r in zip(n_words, rows) if r["label"] == "Human")
        un_words = sum(n for n, r in zip(n_words, rows) if r["label"] == "Uncertain")
        total = max(sum(n_words), 1)

        f_doc, tags = style_features(text, self.lid)
        zdoc = (doc_feats[0] - self.human_feature_mean) / np.maximum(self.human_feature_std, 1e-6)
        coefs = self.fusion.coef_.ravel()[2:]  # weights of the standardised style features
        signals = []
        zs = self.scaler.transform(doc_feats)[0]
        for i, k in enumerate(FEATURE_NAMES):
            signals.append({"name": FEATURE_LABELS[k], "key": k, "value": round(float(doc_feats[0][i]), 3),
                            "z_vs_human": round(float(zdoc[i]), 2), "push": round(float(coefs[i] * zs[i]), 3)})
        signals.sort(key=lambda s: -abs(s["push"]))

        verdict = self.label(p_doc, alpha)
        return {
            "verdict": verdict, "p_ai": round(p_doc, 4), "tau": round(float(tau), 4), "alpha": alpha,
            "share": {"ai": round(ai_words / total, 3), "human": round(hu_words / total, 3),
                      "uncertain": round(un_words / total, 3)},
            "sentences": rows,
            "codemix": {"cmi": round(f_doc["cmi"] * 100, 1), "hindi_share": round(f_doc["hindi_share"], 3),
                        "english_share": round(1 - f_doc["hindi_share"], 3), "switches": int(round(f_doc["switch_rate"] * max(len(tags), 1))),
                        "n_words": len(tags)},
            "signals": signals[:8],
            "warnings": self._warnings(deva, len(tags), f_doc["hindi_share"]),
        }


def selective_threshold(p, y, alpha, delta=0.1):
    """Learn-then-Test (Angelopoulos et al., 2021) with a Bonferroni correction over a fixed grid of
    confidence thresholds. For each threshold t the null hypothesis "error among labelled texts > alpha"
    is tested with an exact binomial test at level delta / len(grid). Every rejected t is valid with
    probability >= 1 - delta; we return the smallest (the one that labels the most texts).
    Returns 1.0001 (label nothing) when no threshold can be certified."""
    conf = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    err = (pred != y).astype(int)
    grid = np.round(np.arange(0.5, 0.9999, 0.025), 3)
    level = delta / len(grid)
    best = 1.0001
    for t in grid[::-1]:
        m = conf >= t
        n = int(m.sum())
        if n == 0:
            continue
        k = int(err[m].sum())
        if binom.cdf(k, n, alpha) <= level:
            best = float(t)
    return best
