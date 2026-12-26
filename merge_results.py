"""Merge transformer and zero-shot results into models/metrics.json so the app shows them."""
import json
import sys
from pathlib import Path

M = Path("models") if len(sys.argv) < 2 or sys.argv[1] == "hinglish" else Path("models") / sys.argv[1]
met = json.loads((M / "metrics.json").read_text())
for extra in ["transformers.json", "zeroshot.json"]:
    p = M / extra
    if not p.exists():
        continue
    for name, r in json.loads(p.read_text()).items():
        met["main"][name] = r["main"]
        for an, m in r.get("attacks", {}).items():
            met["attacks"].setdefault(an, {})[name] = {"ai_only": m}
        if "unseen_gpt4" in r:
            met["unseen_gpt4"][name] = r["unseen_gpt4"]
        met.setdefault("notes", {})[name] = {k: r[k] for k in ("train_minutes", "n_train") if k in r} or \
            ({"n_test": r["main"]["n"]} if "n" in r["main"] else {})
(M / "metrics.json").write_text(json.dumps(met, indent=2))
print("merged:", list(met["main"]))
