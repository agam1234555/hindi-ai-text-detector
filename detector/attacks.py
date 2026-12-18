"""Re-implementations of the IndicDetect Hindi attacks, used for attack-aware training.

The dictionaries are read from a local clone of https://github.com/NLP2CT/IndicDetect
(Attacks/*/hindi_*.json); they are not redistributed here.
"""
import json
import random
import re
from pathlib import Path

_HINDI_WORD = re.compile(r"[\u0900-\u097F]+")
FUNCTION_WORDS = [
    "और", "लेकिन", "परंतु", "या", "तथा", "किंतु", "अथवा", "मगर", "बल्कि", "इसलिए", "क्योंकि",
    "इसीलिए", "अतः", "चूंकि", "यदि", "अगर", "जबकि", "तो", "यानी", "कि", "फिर", "भी", "ही",
    "सिर्फ", "केवल", "मात्र", "अभी", "तक", "बस", "साथ", "बाद", "पहले", "बीच", "द्वारा", "जैसे", "हालांकि",
]
_FW = re.compile(r"(?<!\S)(" + "|".join(map(re.escape, FUNCTION_WORDS)) + r")(?!\S)")


class Attacker:
    def __init__(self, indicdetect_root: str | Path | None = None, seed: int = 0, dicts: dict | None = None):
        if dicts is None:
            root = Path(indicdetect_root) / "Attacks"
            dicts = {
                "misspell": json.loads((root / "Misspelling_Attack/hindi_misspelling.json").read_text("utf-8")),
                "altspell": json.loads((root / "Alternative_Spelling_Attack/hindi_alternative_spelling.json").read_text("utf-8")),
                "synonym": json.loads((root / "Synonym_Swap_Attack/hindi_synonym.json").read_text("utf-8")),
            }
        self.misspell, self.altspell, self.synonym = dicts["misspell"], dicts["altspell"], dicts["synonym"]
        self.rng = random.Random(seed)

    def misspelling(self, t: str) -> str:
        return _HINDI_WORD.sub(lambda m: self.misspell.get(m.group(0), m.group(0)), t)

    def alternative_spelling(self, t: str) -> str:
        def f(m):
            opts = self.altspell.get(m.group(0))
            return self.rng.choice(opts) if opts else m.group(0)
        return _HINDI_WORD.sub(f, t)

    def synonym_swap(self, t: str, rate: float = 0.5) -> str:
        def f(m):
            opts = self.synonym.get(m.group(0))
            return self.rng.choice(opts) if opts and self.rng.random() < rate else m.group(0)
        return _HINDI_WORD.sub(f, t)

    def whitespace(self, t: str, rate: float = 0.2) -> str:
        return re.sub(" ", lambda m: " " * (2 if self.rng.random() < rate else 1), t)

    def perturbation(self, t: str, rate: float = 0.5) -> str:
        out = _FW.sub(lambda m: "" if self.rng.random() < rate else m.group(0), t)
        return re.sub(r" {2,}", " ", out)

    NAMES = ["misspelling", "alternative_spelling", "synonym_swap", "whitespace", "perturbation"]

    def random_attack(self, t: str) -> tuple[str, str]:
        name = self.rng.choice(self.NAMES)
        return getattr(self, name)(t), name
