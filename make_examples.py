"""Pick demo examples from the official IndicDetect Hindi test files (written to models/examples.json)."""
import json
import random
import sys
from pathlib import Path

from detector.text import split_sentences

root = Path(sys.argv[1]) / "Benchmark_Data/Task_Data"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "models") / "examples.json"
rng = random.Random(7)
clean = json.load(open(root / "In_Distribution/Hindi/Test.json", encoding="utf-8"))
miss = json.load(open(root / "Adverisal_Attacks/Hindi/Misspelling_Attacks/Test.json", encoding="utf-8"))


def pick(data, label, domain, n):
    docs = [d for d in data if d["label"] == label and d["domain"] == domain]
    return split_sentences(rng.choice(docs)["text"])[:n]


hum = pick(clean, "Human", "News Writing", 6)
ai = pick(clean, "LLM", "News Writing", 6)
ex = {
    "Human-written news (test set)": " ".join(hum),
    "AI-written news (test set)": " ".join(ai),
    "Mixed: human with 2 AI sentences": " ".join(hum[:2] + ai[:2] + hum[5:6]),
    "AI text after the misspelling attack": " ".join(pick(miss, "LLM", "Academic Writing", 6)),
    "Romanized Hinglish (outside training data)":
        "Mera internship experience bahut accha tha, maine bahut kuch seekha. "
        "Internships serve as a vital bridge between theory and practice. "
        "Pehle week mein toh mujhe kuch samajh hi nahi aa raha tha.",
}
out.write_text(json.dumps(ex, ensure_ascii=False, indent=2), "utf-8")
print(json.dumps(ex, ensure_ascii=False, indent=2)[:1500])
