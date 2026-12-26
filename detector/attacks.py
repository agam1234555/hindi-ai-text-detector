"""Evasion edits used to test (and harden) the detector.

- normalise: lower-case, strip punctuation and digits. Hasan & Hossain (2026) report that this
  pushes zero-shot detectors to chance on code-mixed text.
- humanise: rewrite words into chat short forms (nahi -> nhi, hai -> h, please -> plz) and drop
  vowels, imitating how people actually type Hinglish.
- typos: random character deletions, swaps and duplications.
"""
import random
import re

SHORT = {
    "nahi": ["nhi", "ni", "nai"], "nahin": ["nhi"], "hai": ["h", "he"], "hain": ["h", "hn"], "kar": ["kr"],
    "karna": ["krna"], "karo": ["kro"], "karke": ["krke"], "raha": ["rha"], "rahi": ["rhi"], "rahe": ["rhe"],
    "bahut": ["bht", "bhot", "bhut"], "mujhe": ["mjhe", "mujhe"], "tumhe": ["tmhe"], "kya": ["kya", "kia"],
    "please": ["plz", "pls"], "you": ["u"], "your": ["ur"], "are": ["r"], "thanks": ["thx", "thnx"],
    "okay": ["ok", "okk"], "message": ["msg"], "good": ["gud"], "kuch": ["kch", "kuchh"], "sab": ["sb"],
    "kyun": ["kyu", "q"], "acha": ["achha", "accha"], "theek": ["thik"], "aur": ["or"], "bhi": ["bhi", "b"],
    "yaar": ["yr", "yrr"], "abhi": ["abi"], "hum": ["hm"], "tum": ["tm"], "matlab": ["mtlb"], "pata": ["pta"],
    # English chat forms (used for English and for the English words inside Hinglish)
    "because": ["cuz", "bc", "coz"], "though": ["tho"], "really": ["rly", "rlly"], "people": ["ppl"],
    "something": ["smth"], "tomorrow": ["tmrw", "tmr"], "tonight": ["tonite", "2nite"], "about": ["abt"],
    "what": ["wat", "wht"], "know": ["kno", "knw"], "love": ["luv"], "with": ["w"], "for": ["4"], "to": ["2", "to"],
    "you're": ["ur", "youre"], "i'm": ["im"], "don't": ["dont"], "can't": ["cant"], "going": ["goin"],
    "probably": ["prob", "prolly"], "seriously": ["srsly"], "whatever": ["wtv"], "right": ["rite"], "see": ["c"],
}
PUNCT = re.compile(r"[^\w\s'\u0900-\u0963\u0971-\u097F]|\d")  # keeps Devanagari vowel signs


def normalise(text, rng=None):
    t = PUNCT.sub(" ", text.lower())
    return re.sub(r"\s+", " ", t).strip()


def _drop_vowels(w, rng):
    if len(w) <= 3:
        return w
    inner = [c for i, c in enumerate(w) if i == 0 or i == len(w) - 1 or c not in "aeiou" or rng.random() > 0.5]
    return "".join(inner)


def humanise(text, rng=None, p=0.5):
    rng = rng or random.Random(0)
    out = []
    for w in text.split():
        core = re.sub(r"[^\w']", "", w).lower()
        tail = w[len(w.rstrip(".,!?")):]
        if core in SHORT and rng.random() < p + 0.3:
            out.append(rng.choice(SHORT[core]) + (tail if rng.random() < 0.3 else ""))
        elif core.isalpha() and rng.random() < p * 0.3:
            out.append(_drop_vowels(core, rng))
        else:
            out.append(w.lower() if rng.random() < 0.7 else w)
    t = " ".join(out)
    if rng.random() < 0.6:
        t = t.rstrip(".!")
    return t


def typos(text, rng=None, rate=0.04):
    rng = rng or random.Random(0)
    cs = list(text)
    out = []
    i = 0
    while i < len(cs):
        c = cs[i]
        r = rng.random()
        if c.isalpha() and r < rate / 3:
            pass  # deletion
        elif c.isalpha() and r < 2 * rate / 3 and i + 1 < len(cs) and cs[i + 1].isalpha():
            out += [cs[i + 1], c]
            i += 1
        elif c.isalpha() and r < rate:
            out += [c, c]
        else:
            out.append(c)
        i += 1
    return "".join(out)


ATTACKS = {"normalise": normalise, "humanise": humanise, "typos": typos}
# The humaniser's short forms exist only in Roman script, so Hindi (Devanagari) uses the other two.
LANG_ATTACKS = {"hinglish": ["normalise", "humanise", "typos"], "en": ["normalise", "humanise", "typos"],
                "hi": ["normalise", "typos"]}
ATTACK_LABELS = {"normalise": "Lower-case, no punctuation", "humanise": "Chat short forms (humaniser)",
                 "typos": "Random typos"}
