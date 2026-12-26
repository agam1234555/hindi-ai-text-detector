"""Word-level language identification (Hindi vs English) for Roman-script Hinglish and
code-mixing / writing-style features.

The language identifier is a character n-gram logistic regression trained on the
word-level language tags of the SemEval-2020 SentiMix Hinglish corpus (Patwa et al., 2020).
The Code-Mixing Index follows Das & Gambäck (2014)."""
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .text import tokens, words

# Chat-style short forms that people type and LLMs rarely produce.
SMS_FORMS = {
    "h", "hn", "nhi", "nai", "ni", "kr", "krna", "krke", "kro", "rha", "rhi", "rhe", "bhut", "bht", "bhot",
    "mko", "mjhe", "mujhko", "tmhe", "tm", "hm", "ky", "kya", "ke", "k", "b", "bi", "abi", "aur", "or", "u",
    "ur", "r", "pls", "plz", "msg", "thx", "thnx", "tnx", "gud", "gn", "gm", "lol", "bc", "yr", "yrr", "bro",
    "bhai", "sir", "ji", "acha", "accha", "achha", "thik", "theek", "ok", "okk", "hmm", "hmmm", "haan", "ha",
    "nahi", "nhin", "nahin", "kuch", "kch", "kuchh", "sb", "sab", "hai", "ho", "hu", "hoon", "tha", "thi",
}
SMS_ONLY = {"h", "hn", "nhi", "nai", "ni", "kr", "krna", "krke", "kro", "rha", "rhi", "rhe", "bht", "bhot",
            "mko", "mjhe", "tmhe", "ky", "k", "b", "bi", "abi", "u", "ur", "r", "pls", "plz", "msg", "thx",
            "thnx", "tnx", "gud", "gn", "gm", "lol", "bc", "yr", "yrr", "okk", "hmm", "hmmm", "kch", "sb", "nhin"}
VOWELS = set("aeiou")


@dataclass
class LangID:
    vec: TfidfVectorizer
    clf: LogisticRegression
    cache: dict

    @classmethod
    def train(cls, conll_path: str, translit_paths=(), english_words=()):
        """Hindi examples: Roman spellings from Hindi transliteration lists plus words tagged Hin
        in SentiMix. English examples: frequent English words (wordfreq) plus words tagged Eng.
        Each unique word is one example, labelled by majority vote across sources."""
        votes = {}
        for line in open(conll_path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) == 2 and p[1] in ("Hin", "Eng") and p[0].isalpha():
                votes.setdefault(p[0].lower(), []).append(1 if p[1] == "Hin" else 0)
        hindi = set()
        for path in translit_paths:
            for line in open(path, encoding="utf-8"):
                p = line.strip().split("\t")
                if len(p) >= 2:
                    a, b = p[0].strip().lower(), p[1].strip().lower()
                    rom = a if a.isascii() else b
                    if rom.isalpha() and rom.isascii():
                        hindi.add(rom)
        eng_rank = {w: i for i, w in enumerate(english_words) if w.isalpha() and w.isascii()}
        W, Y = [], []
        for w in set(votes) | hindi | set(eng_rank):
            v = votes.get(w, [])
            score = (sum(v) + 3 * (w in hindi)) / (len(v) + 3 * (w in hindi) + ((3 if eng_rank[w] < 20000 else 1) if w in eng_rank else 0)) \
                if (v or w in hindi or w in eng_rank) else 0.5
            if w in hindi and w in eng_rank and eng_rank[w] < 3000 and not v:
                continue  # ambiguous and unattested
            W.append(w)
            Y.append(int(score >= 0.5))
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=4.0, max_iter=3000)
        clf.fit(vec.fit_transform(W), Y)
        lid = cls(vec, clf, {})
        lid.lexicon = {w: y for w, y in zip(W, Y)}
        lid.n_train_words = len(W)
        return lid

    def prob_hindi(self, ws):
        ws = [w.lower() for w in ws]
        for w in ws:  # a word written in Devanagari is Hindi
            if w and "\u0900" <= w[0] <= "\u097F":
                self.cache[w] = 0.99
        lex = getattr(self, "lexicon", {})
        for w in set(ws):
            if w in lex and w not in self.cache:
                self.cache[w] = 0.9 if lex[w] else 0.1
        todo = [w for w in set(ws) if w not in self.cache]
        if todo:
            p = self.clf.predict_proba(self.vec.transform(todo))[:, 1]
            self.cache.update(zip(todo, p.tolist()))
            if len(self.cache) > 200_000:
                self.cache.clear()
        return [self.cache.get(w, 0.5) for w in ws]

    def tag(self, ws):
        return ["hi" if p >= 0.5 else "en" for p in self.prob_hindi(ws)]


FEATURE_NAMES = [
    "cmi", "switch_rate", "hindi_share", "n_words_log", "avg_word_len", "type_token_ratio",
    "punct_rate", "end_punct", "capital_start", "upper_rate", "digit_rate", "sms_rate",
    "no_vowel_rate", "elongation_rate", "comma_rate", "word_len_std",
]
FEATURE_LABELS = {
    "cmi": "Code-Mixing Index", "switch_rate": "Language switches per word", "hindi_share": "Hindi word share",
    "n_words_log": "Length (log words)", "avg_word_len": "Average word length", "type_token_ratio": "Vocabulary variety",
    "punct_rate": "Punctuation per word", "end_punct": "Ends with punctuation", "capital_start": "Starts with capital",
    "upper_rate": "Capitalised words", "digit_rate": "Numbers", "sms_rate": "Chat short forms (nhi, kr, h...)",
    "no_vowel_rate": "Vowel-dropped words (bht, kr...)", "elongation_rate": "Stretched words (sooo)",
    "comma_rate": "Commas per word", "word_len_std": "Word length spread",
}


def cmi(tags):
    """Code-Mixing Index (Das & Gambäck, 2014): 100 * (1 - max_lang / (n - u)); here every word
    is tagged hi or en, so u = 0."""
    n = len(tags)
    if n == 0:
        return 0.0
    c = Counter(tags)
    return 100.0 * (1 - max(c.values()) / n)


def style_features(text: str, lid: LangID):
    toks = tokens(text)
    ws = words(text)
    n = max(len(ws), 1)
    tags = lid.tag(ws) if ws else []
    switches = sum(1 for a, b in zip(tags, tags[1:]) if a != b)
    low = [w.lower() for w in ws]
    lens = [len(w) for w in ws] or [0]
    punct = [t for t in toks if not t[0].isalnum()]
    f = {
        "cmi": cmi(tags) / 100,
        "switch_rate": switches / n,
        "hindi_share": (tags.count("hi") / n) if tags else 0.0,
        "n_words_log": math.log1p(len(ws)),
        "avg_word_len": float(np.mean(lens)),
        "type_token_ratio": len(set(low)) / n,
        "punct_rate": len(punct) / n,
        "end_punct": float(bool(toks) and toks[-1] in ".!?।"),
        "capital_start": float(bool(ws) and ws[0][0].isupper()),
        "upper_rate": sum(w[0].isupper() for w in ws) / n,
        "digit_rate": sum(t.isdigit() for t in toks) / n,
        "sms_rate": sum(w in SMS_ONLY for w in low) / n,
        "no_vowel_rate": sum(len(w) >= 2 and w.isascii() and not (set(w) & VOWELS) and "y" not in w for w in low) / n,
        "elongation_rate": sum(bool(re.search(r"(.)\1\1", w)) for w in low) / n,
        "comma_rate": text.count(",") / n,
        "word_len_std": float(np.std(lens)),
    }
    return f, tags


def feature_matrix(texts, lid: LangID):
    return np.array([[style_features(t, lid)[0][k] for k in FEATURE_NAMES] for t in texts], dtype=np.float32)
