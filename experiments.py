"""Generalisation experiments: leave-one-domain-out and cross-generator (results/generalisation.json).

    python experiments.py --indicdetect IndicDetect
"""
import argparse
import json
import random
import time
from pathlib import Path

from detector.attacks import Attacker
from detector.pipeline import build, doc_metrics, load, sentence_eval, stitch

DOMAINS = {"Academic Writing": "Test_Academic", "News Writing": "Test_News",
           "Creative Writing": "Test_Creative", "Movie Reviews": "Test_Reviews"}
GENS = ["GPT-4.1", "Qwen_Plus", "DeepSeek_v3"]


def unfamiliar_rate(det, docs, rng, n=1500):
    from detector.pipeline import sents
    from detector.text import normalize
    ss, _ = sents(docs)
    ss = rng.sample(ss, min(n, len(ss)))
    _, sims = det.neighbours(det.vectorizer.transform([normalize(s) for s in ss]), 1)
    return round(float((sims[:, 0] < det.ood_sim).mean()), 4)


def summary(det, docs, rng):
    d = doc_metrics(det, docs, "full")
    s = sentence_eval(det, stitch(docs, rng, 300), alphas=(0.05,))
    return {"doc_auroc": d["auroc"], "doc_macro_f1": d["macro_f1"], "false_ai_on_human": float(d["false_ai_on_human"]),
            "missed_ai": float(d["missed_ai"]), "unfamiliar_rate": unfamiliar_rate(det, docs, rng),
            "sentence_f1": s["forced_f1"]["tagger"], "coverage_at_0.05": s["selective"]["0.05"]["coverage"],
            "error_at_0.05": s["selective"]["0.05"]["error_on_decided"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indicdetect", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    t0 = time.time()
    root = Path(a.indicdetect)
    task = root / "Benchmark_Data/Task_Data"
    atk = Attacker(root, seed=a.seed)
    res = {"leave_one_domain_out": {}, "cross_generator": {}}

    train_all = load(task / "In_Distribution/Hindi/Train.json")
    for dom, test_name in DOMAINS.items():
        det = build([d for d in train_all if d[2] != dom], atk, seed=a.seed, with_baseline=False, log=lambda *_: None)
        rng = random.Random(a.seed)
        unseen = load(task / f"In_Distribution_Domain/Hindi/{test_name}.json")
        seen = [d for d in load(task / "In_Distribution/Hindi/Test.json") if d[2] != dom]
        seen = rng.sample(seen, 2000)
        res["leave_one_domain_out"][dom] = {"seen_domains": summary(det, seen, rng), "unseen_domain": summary(det, unseen, rng)}
        print(dom, res["leave_one_domain_out"][dom], f"({time.time()-t0:.0f}s)", flush=True)
        save(res, a.out)

    for g in GENS:
        det = build(load(task / f"Multi_Generator/Hindi/{g}/Train.json"), atk, seed=a.seed, with_baseline=False,
                    log=lambda *_: None)
        res["cross_generator"][g] = {}
        for h in GENS:
            docs = load(task / f"Multi_Generator/Hindi/{h}/Test.json")
            res["cross_generator"][g][h] = summary(det, random.Random(a.seed).sample(docs, 2000), random.Random(a.seed))
        print(g, res["cross_generator"][g], f"({time.time()-t0:.0f}s)", flush=True)
        save(res, a.out)
    print("saved")


def save(res, out):
    out = Path(out)
    out.mkdir(exist_ok=True)
    (out / "generalisation.json").write_text(json.dumps(res, indent=2), "utf-8")


if __name__ == "__main__":
    main()
