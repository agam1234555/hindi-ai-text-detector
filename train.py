"""Train, calibrate and evaluate the demo detector on IndicDetect Hindi.

    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/NLP2CT/IndicDetect
    python train.py --indicdetect IndicDetect --out models
"""
import argparse
import json
import random
import time
from pathlib import Path

import joblib

from detector.attacks import Attacker
from detector.pipeline import build, doc_metrics, load, sentence_eval, stitch

ATTACK_SETS = {
    "Paraphrase (back-translation)": "Paraphase_Attacks",
    "Perturbation": "Petrubation_Attacks",
    "Whitespace": "White_Space_Attacks",
    "Insert paragraph": "Insert_Paragraph_Attacks",
    "Alternative spelling": "Alternative_Spelling_Attacks",
    "Misspelling": "Misspelling_Attacks",
    "Synonym swap": "Synonym_Swap_Attacks",
}
VARIANTS = ["baseline", "augmented", "tagger", "full"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indicdetect", required=True)
    ap.add_argument("--out", default="models")
    ap.add_argument("--eval-docs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    t0 = time.time()
    root = Path(a.indicdetect)
    task = root / "Benchmark_Data/Task_Data"
    atk = Attacker(root, seed=a.seed)

    det = build(load(task / "In_Distribution/Hindi/Train.json"), atk, seed=a.seed)
    det.attack_dicts = {"misspell": atk.misspell, "altspell": atk.altspell, "synonym": atk.synonym}
    print(f"built ({time.time()-t0:.0f}s)")

    tests = {"Clean (no attack)": task / "In_Distribution/Hindi/Test.json"}
    tests.update({k: task / "Adverisal_Attacks/Hindi" / v / "Test.json" for k, v in ATTACK_SETS.items()})
    res = {"doc_level": {}, "sentence_level": {}}
    for name, path in tests.items():
        docs = random.Random(a.seed).sample(load(path), a.eval_docs)
        res["doc_level"][name] = {v: doc_metrics(det, docs, v) for v in VARIANTS}
        print(name, {v: res["doc_level"][name][v]["macro_f1"] for v in VARIANTS}, f"({time.time()-t0:.0f}s)")
    for name in ("Clean (no attack)", "Misspelling", "Alternative spelling", "Synonym swap", "Paraphrase (back-translation)"):
        mixed = stitch(load(tests[name]), random.Random(a.seed + 1), 600)
        res["sentence_level"][name] = sentence_eval(det, mixed)
        print("sentence", name, res["sentence_level"][name]["forced_f1"], res["sentence_level"][name]["selective"]["0.05"])

    res["notes"] = (
        f"{a.eval_docs} documents sampled per official test file (seed {a.seed}). Variants: baseline = n-gram logistic "
        "regression trained on clean text, threshold 0.5; augmented = + attack-aware training; tagger = + context "
        "tagger; full = + attack gate with per-regime thresholds. Sentence level: stitched mixed documents built from "
        "the official test files; selective = risk-controlled abstention (Learn-then-Test, delta = 0.1). Caveats: the "
        "released White_Space test file is identical to the clean test file; Insert-paragraph matches clean after "
        "whitespace normalisation; only AI documents are attacked in IndicDetect.")
    det.meta["results"] = res
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(det, out / "detector.joblib", compress=3)
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), "utf-8")
    print(f"saved ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
