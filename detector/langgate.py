"""Supported-language gate: says whether a text is in one of the three supported languages
(Hinglish, English, Hindi) or in some other language, before the router picks a detector.

Step 1, script: the letters' writing system is read from Unicode. Only Latin and Devanagari are
supported, so Bengali, Tamil, Urdu (Arabic script) and so on are rejected with the script's name.
Step 2, within a script: a character n-gram classifier (the standard approach to language
identification, Cavnar & Trenkle 1994; Lui & Baldwin 2012) separates Hindi from other Devanagari
languages (Marathi, Nepali, Sanskrit, Bhojpuri, Maithili, Newari...), and English/Hinglish from
other Latin-script languages (French, Spanish, Indonesian, Swahili...)."""
import unicodedata
from collections import Counter

# First word of a letter's Unicode name -> script shown to the user. web/detector.js uses the same list.
SCRIPTS = {"LATIN": "Latin", "DEVANAGARI": "Devanagari", "BENGALI": "Bengali", "TAMIL": "Tamil", "TELUGU": "Telugu",
           "KANNADA": "Kannada", "MALAYALAM": "Malayalam", "GUJARATI": "Gujarati", "GURMUKHI": "Gurmukhi", "ORIYA": "Odia",
           "ARABIC": "Arabic", "CYRILLIC": "Cyrillic", "GREEK": "Greek", "CJK": "Chinese", "HIRAGANA": "Japanese",
           "KATAKANA": "Japanese", "HANGUL": "Korean", "THAI": "Thai", "HEBREW": "Hebrew", "SINHALA": "Sinhala",
           "TIBETAN": "Tibetan", "GEORGIAN": "Georgian", "ARMENIAN": "Armenian", "ETHIOPIC": "Ethiopic"}


def script_of(c):
    try:
        return SCRIPTS.get(unicodedata.name(c).split()[0], "Other")
    except ValueError:
        return "Other"


def script_shares(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return {}, 0
    cnt = Counter(script_of(c) for c in letters)
    return {k: v / len(letters) for k, v in cnt.most_common()}, len(letters)


class LangGate:
    """gates: {"Latin": NgramModel, "Devanagari": NgramModel}; p(supported) >= tau[script] passes."""

    def __init__(self, gates, tau):
        self.gates, self.tau = gates, tau

    def check(self, text):
        shares, n = script_shares(text)
        if not n:
            return {"supported": True, "script": None, "p_supported": None}
        top, share = next(iter(shares.items()))
        if top not in self.gates or shares.get("Latin", 0) + shares.get("Devanagari", 0) < 0.5:
            return {"supported": False, "script": top, "p_supported": 0.0,
                    "reason": f"This text is written in {top} script. HinglishGuard supports Hinglish, English and Hindi only."}
        import numpy as np
        p = float(1 / (1 + np.exp(-self.gates[top].logit([text])[0])))
        ok = p >= self.tau[top]
        out = {"supported": bool(ok), "script": top, "p_supported": round(p, 3)}
        if not ok:
            other = "another language written in Devanagari (for example Marathi, Nepali or Sanskrit)" if top == "Devanagari" \
                else "a language other than English or Hinglish (for example French, Spanish or Indonesian)"
            out["reason"] = f"This looks like {other}. HinglishGuard supports Hinglish, English and Hindi only."
        return out
