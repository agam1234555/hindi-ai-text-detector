"""Pick the right detector for a text: Hindi (Devanagari), Hinglish (Roman-script Hindi mixed with
English) or English. Script decides Hindi; for Roman script, the share of words the word-level
language identifier tags as Hindi decides between Hinglish and English (threshold 30%, the same
rule used to build the Hinglish and English datasets)."""
from .text import clean, is_devanagari, words

LANGS = {"hinglish": "Hinglish", "en": "English", "hi": "Hindi"}
UNSUPPORTED = "other"


def detect_language(text, lid, gate=None):
    """gate: an optional detector.langgate.LangGate. When it says the text is in another language,
    the result is "other" and info["reason"] says why."""
    t = clean(text)
    if gate is not None:
        g = gate.check(t)
        if not g["supported"]:
            return UNSUPPORTED, {"script": g["script"], "p_supported": g["p_supported"], "reason": g["reason"]}
    deva = is_devanagari(t)
    ws = [w for w in words(t) if w.isascii()]
    tags = lid.tag(ws) if ws else []
    hindi_share = tags.count("hi") / len(tags) if tags else 0.0
    if deva >= 0.5:
        lang = "hi"
    elif hindi_share >= 0.3:
        lang = "hinglish"
    else:
        lang = "en"
    return lang, {"devanagari_share": round(deva, 3), "roman_hindi_share": round(hindi_share, 3)}
