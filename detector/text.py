"""Text cleaning, sentence splitting and tokenisation for Hinglish (Roman script), English and
Hindi (Devanagari)."""
import re
import unicodedata

URL = re.compile(r"https?\s*:?\s*/\s*/\s*\S+|www\.\S+|\b(?:t|pic\.twitter)\s*\.\s*com?\s*/\s*\S+|\bco\s*/\s*[A-Za-z0-9]{6,}\b")
MENTION = re.compile(r"@\s*_?\s*\w+")
EMOJI_NAME = re.compile(r":[A-Za-z0-9_\-]+:")
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]")
L = "A-Za-z\u0900-\u0963\u0971-\u097F"   # Latin letters plus Devanagari letters, vowel signs and virama
TOKEN = re.compile(rf"[{L}]+(?:'[A-Za-z]+)?|\d+|[^\s{L}\d]")
SENT_END = re.compile(r"(?<=[.!?।])\s+|\n+")


def clean(text: str) -> str:
    """The same cleaning is applied to human and AI text, so the model cannot learn
    dataset artefacts such as tweet links, user mentions or emoji codes."""
    t = unicodedata.normalize("NFKC", text)
    t = URL.sub(" ", t)
    t = MENTION.sub(" ", t)
    t = EMOJI_NAME.sub(" ", t)
    t = EMOJI.sub(" ", t)
    t = t.replace("…", " ").replace("#", " ").replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"')
    t = re.sub(r"\bRT\b", " ", t)
    t = re.sub(r"\s+([.,!?;:)])", r"\1", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def tokens(text: str):
    return TOKEN.findall(text)


def words(text: str):
    return [w for w in TOKEN.findall(text) if w[0].isalpha()]


def split_sentences(text: str, max_words: int = 40):
    """Split on sentence punctuation and new lines; long unpunctuated runs (common in
    chat-style Hinglish) are cut into chunks of at most `max_words` words."""
    out = []
    for part in SENT_END.split(text):
        part = part.strip()
        if not part:
            continue
        ws = part.split()
        for i in range(0, len(ws), max_words):
            chunk = " ".join(ws[i:i + max_words])
            if chunk:
                out.append(chunk)
    return out


def is_devanagari(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("\u0900" <= c <= "\u097F" for c in letters) / len(letters)
