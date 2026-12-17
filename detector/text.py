"""Text cleaning, sentence splitting and script checks for Hindi."""
import re
import unicodedata

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LATIN = re.compile(r"[A-Za-z]")
# Split after Hindi danda, double danda, ?, ! or a full stop that ends a sentence, and on line breaks.
_SENT_SPLIT = re.compile(r"(?<=[।॥?!])\s+|(?<=[^\d]\.)\s+|\n+")
# Markdown left in LLM output (**bold**, # headings, bullets) is a label shortcut, so it is removed.
_MARKDOWN = re.compile(r"\*\*|__|^#+\s*|^\s*[-*•]\s+|^\s*\d+[.)]\s+", re.MULTILINE)
_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")
# A Latin "|" typed in place of the danda (common on keyboards without Devanagari punctuation).
_PIPE_DANDA = re.compile(r"(?<=[\u0900-\u097F])\s*\|(?=\s|$)")


def normalize(text: str) -> str:
    """Canonical form used for features. Keeps spelling as written (attacks stay visible)."""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = _PIPE_DANDA.sub("।", text)
    text = _MARKDOWN.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# Sentence-final auxiliaries. The IndicDetect misspelling attack deletes the danda after these
# ("है।" -> "है"), so long unpunctuated runs are re-split after them.
_FINAL_AUX = {"है", "हैं", "था", "थी", "थे", "थीं", "हो", "हों", "गया", "गई", "गए", "गईं", "किया", "दिया", "दी",
              "होगा", "होगी", "होंगे", "हुआ", "हुई", "जाएगा", "जाती", "जाता", "चाहिए", "रहा", "रही", "रहे", "सकता",
              "सकती", "सकते", "लिया", "ली", "करता", "करती", "करते", "हूँ", "हूं"}
_MAX_WORDS = 45


def _resplit(chunk: str) -> list[str]:
    words = chunk.split()
    if len(words) <= _MAX_WORDS:
        return [chunk]
    out, cur = [], []
    for w in words:
        cur.append(w)
        if (w in _FINAL_AUX and len(cur) >= 6) or len(cur) >= _MAX_WORDS:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out


def split_sentences(text: str, min_chars: int = 12) -> list[str]:
    """Split a document into sentences; very short fragments are merged into the previous one.

    Runs longer than 45 words with no punctuation are re-split after sentence-final verbs.
    """
    raw = unicodedata.normalize("NFC", text)
    raw = _ZERO_WIDTH.sub("", raw)
    raw = _PIPE_DANDA.sub("।", raw)
    raw = _MARKDOWN.sub("", raw)
    parts = [q for p in _SENT_SPLIT.split(raw) if p and p.strip() for q in _resplit(p.strip())]
    out: list[str] = []
    for p in parts:
        if out and len(p) < min_chars:
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


def script_profile(text: str) -> dict:
    """Share of Devanagari vs Latin letters. Romanized Hindi is outside the training data."""
    dev = len(DEVANAGARI.findall(text))
    lat = len(LATIN.findall(text))
    total = max(dev + lat, 1)
    return {"devanagari": dev / total, "latin": lat / total}
