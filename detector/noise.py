"""Dictionary-free edits used for the "unseen attack" test and the app's Attack lab.

None of these is used in training (training uses the IndicDetect attacks in attacks.py), so they show
how the detector behaves on kinds of editing it has never seen.
"""
import random
import re

_HINDI_WORD = re.compile(r"[ऀ-ॿ]+")
# Vowel-sign and letter pairs people commonly confuse when typing Hindi.
_SWAPS = {
    "ि": "ी", "ी": "ि",   # ि ↔ ी
    "ु": "ू", "ू": "ु",   # ु ↔ ू
    "ं": "ँ", "ँ": "ं",   # ं ↔ ँ
    "श": "ष", "ष": "श",   # श ↔ ष
    "व": "ब", "ब": "व",   # व ↔ ब
}
_NUKTA = "़"
_FILLERS = ["वैसे", "दरअसल", "असल में", "मतलब", "सच कहूँ तो"]


class Noise:
    NAMES = {
        "matra_typos": "Typing mistakes (vowel signs, श/ष, व/ब)",
        "drop_nukta": "Remove nukta (ज़ → ज)",
        "zero_width": "Hidden zero-width characters",
        "pipe_danda": "Danda typed as |",
        "drop_danda": "Remove sentence-ending dandas",
        "fillers": "Insert spoken fillers (वैसे, दरअसल…)",
    }

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def matra_typos(self, t: str, rate: float = 0.25) -> str:
        def f(m):
            w = m.group(0)
            if self.rng.random() >= rate:
                return w
            idx = [i for i, ch in enumerate(w) if ch in _SWAPS]
            if not idx:
                return w
            i = self.rng.choice(idx)
            return w[:i] + _SWAPS[w[i]] + w[i + 1:]
        return _HINDI_WORD.sub(f, t)

    def drop_nukta(self, t: str, rate: float = 1.0) -> str:
        return "".join(ch for ch in t if ch != _NUKTA or self.rng.random() >= rate)

    def zero_width(self, t: str, rate: float = 0.15) -> str:
        return re.sub(r"(?<=[ऀ-ॿ])(?=[ऀ-ॿ])",
                      lambda m: "‌" if self.rng.random() < rate else "", t)

    def pipe_danda(self, t: str, rate: float = 1.0) -> str:
        return re.sub("।", lambda m: "|" if self.rng.random() < rate else "।", t)

    def drop_danda(self, t: str, rate: float = 0.7) -> str:
        return re.sub("।", lambda m: "" if self.rng.random() < rate else "।", t)

    def fillers(self, t: str, rate: float = 0.5) -> str:
        return re.sub(r"(?<=[।?!])\s+", lambda m: f" {self.rng.choice(_FILLERS)} " if self.rng.random() < rate else m.group(0), t)

    def apply(self, name: str, t: str, rate: float | None = None) -> str:
        fn = getattr(self, name)
        return fn(t) if rate is None else fn(t, rate)
