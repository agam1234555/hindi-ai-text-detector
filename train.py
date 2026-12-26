"""Build a human-vs-AI dataset for one language, train all models, evaluate and save artefacts.

  python train.py --lang hinglish   # Roman-script Hinglish (default)
  python train.py --lang en         # English
  python train.py --lang hi         # Hindi in Devanagari (IndicDetect)

Inputs (see README):
  hinglish: data/data_human.json, data/gen_*.jsonl (Llama-3.2-3B, Qwen2.5-3B, Gemma-3-4B), GPT-4
            Hinglish conversations (unseen test).
  en:       data/en/data_human_en.json, data/en/gen_en_*.jsonl (same three LLMs, same prompts),
            HC3 ChatGPT answers (unseen test).
  hi:       IndicDetect Hindi (GPT-4.1, DeepSeek-V3, Qwen-Plus) plus its adversarial test sets.
"""
import argparse
import glob
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from detector.attacks import ATTACKS as ALL_ATTACKS, LANG_ATTACKS
from detector.codemix import LangID, feature_matrix
from detector.model import Detector, NgramModel
from detector.text import clean, is_devanagari, split_sentences, words

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="models")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lang", choices=["hinglish", "en", "hi"], default="hinglish")
ap.add_argument("--indicdetect", default="data/raw/IndicDetect")
args = ap.parse_args()
D = Path(args.data)
LANG = args.lang
OUT = Path(args.out) / LANG if LANG != "hinglish" else Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(args.seed)
np.random.seed(args.seed)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- language identifier
R = D / "raw/Mohitasudani_Sentimix-hinglish"
from wordfreq import top_n_list  # noqa: E402  (training-time only dependency)

lid = LangID.train(str(R / "Data_train/train_conll.txt"),
                   [str(R / "Data_add/hindi_english_transliteration.txt"),
                    str(R / "Data_add/crowd-indic-transliteration-data-master/crowd_transliterations.hi-en.txt")],
                   top_n_list("en", 30000))
log("LID trained on", lid.n_train_words, "words")
ATTACKS = {k: ALL_ATTACKS[k] for k in LANG_ATTACKS[LANG]}
PROPOSED = "HinglishGuard (proposed)"


def hinglish_ok(t):
    ws = words(t)
    if len(ws) < 4 or len(ws) > 80 or is_devanagari(t) > 0.05:
        return False
    tags = lid.tag(ws)
    return 0.3 <= tags.count("hi") / len(tags)


# ---------------------------------------------------------------- data
def english_ok(t):
    ws = words(t)
    if len(ws) < 4 or len(ws) > 80 or is_devanagari(t) > 0.05:
        return False
    tags = lid.tag(ws)
    return tags.count("hi") / len(tags) < 0.3


def hindi_ok(t):
    ws = words(t)
    return 6 <= len(ws) <= 80 and is_devanagari(t) > 0.8


KEEP = {"hinglish": hinglish_ok, "en": english_ok, "hi": hindi_ok}[LANG]


def dedupe_filter(rows):
    seen, out = set(), []
    for x in rows:
        k = x["text"].lower()
        if k in seen or not KEEP(x["text"]):
            continue
        seen.add(k)
        out.append(x)
    return out


def length_matched_sample(pool, targets, k_per_target=1):
    """For each AI text, draw a human text of the same style with a similar word count, so the
    detector cannot win just by text length."""
    by = defaultdict(list)
    for h in pool:
        by[(h["style"], min(len(words(h["text"])) // 4, 15))].append(h)
    for v in by.values():
        rng.shuffle(v)
    used, out = set(), []
    for a in targets:
        b = min(len(words(a["text"])) // 4, 15)
        for d in [0, -1, 1, -2, 2, -3, 3, -4, 4]:
            cand = by.get((a["style"], b + d), [])
            while cand and id(cand[-1]) in used:
                cand.pop()
            if cand:
                h = cand.pop()
                used.add(id(h))
                out.append(h)
                break
    return out


def stratified_split(rows, cuts=(0.6, 0.7, 0.85)):
    groups = defaultdict(list)
    for x in rows:
        groups[(x["label"], x["style"], x["source"])].append(x)
    sp = {"train": [], "valA": [], "valB": [], "test": []}
    for g in groups.values():
        n = len(g)
        a, b, c = (int(f * n) for f in cuts)
        sp["train"] += g[:a]
        sp["valA"] += g[a:b]
        sp["valB"] += g[b:c]
        sp["test"] += g[c:]
    for k in sp:
        rng.shuffle(sp[k])
    return sp


def passages(doc, lo=25, hi=60):
    """Cut a long document into passages of whole sentences, about lo-hi words each."""
    out, cur = [], []
    for s_ in split_sentences(clean(doc)):
        cur.append(s_)
        n = sum(len(x.split()) for x in cur)
        if n >= lo:
            if n <= hi:
                out.append(" ".join(cur))
            cur = []
    return out


EXTRA_ATTACK_SETS = {}   # name -> list of rows (already attacked), Hindi only
UNSEEN_NAME = None

if LANG in ("hinglish", "en"):
    if LANG == "hinglish":
        human_all = json.load(open(D / "data_human.json"))
        ai_files = sorted(glob.glob(str(D / "gen_*.jsonl")))
    else:
        human_all = json.load(open(D / "en/data_human_en.json"))
        ai_files = sorted(glob.glob(str(D / "en/gen_en_*.jsonl")))
    seed_pool = set()   # human texts shown to the LLMs inside prompts are never used as data
    for s_ in ["tweet", "chat", "command"]:
        seed_pool.update(x["text"] for x in [h for h in human_all if h["style"] == s_][:1500])
    human = [dict(h, text=clean(h["text"])) for h in human_all if h["text"] not in seed_pool]
    ai = []
    for f in ai_files:
        for line in open(f, encoding="utf-8"):
            x = json.loads(line)
            x["text"] = clean(x["text"])
            ai.append(x)
    human, ai = dedupe_filter(human), dedupe_filter(ai)
    log("after filter: human", Counter(h["style"] for h in human), "ai", Counter((a["source"], a["style"]) for a in ai))
    human_sel = length_matched_sample(human, ai)
    log("length-matched human sample:", len(human_sel), "for", len(ai), "AI texts")
    rows = [dict(x, label=0) for x in human_sel] + [dict(x, label=1) for x in ai]
    rng.shuffle(rows)
    split = stratified_split(rows)
    used_texts = {x["text"] for x in rows}
    gpt = []
    if LANG == "hinglish":
        # unseen generator: GPT-4 Hinglish conversations (skmanish/hinglish-conv-dataset) vs unseen human chat
        UNSEEN_NAME = "GPT-4 (Hinglish conversations)"
        for f in sorted(glob.glob(str(D / "raw/skmanish_hinglish-conv-dataset/conversations/*.txt"))):
            for line in open(f, encoding="utf-8"):
                if ":" in line:
                    t = clean(line.split(":", 1)[1])
                    if hinglish_ok(t):
                        gpt.append({"text": t, "label": 1, "source": "gpt-4 (unseen)", "style": "chat"})
        rng.shuffle(gpt)
        gpt = gpt[:1000]
        human_rest = [h for h in human if h["text"] not in used_texts and h["style"] in ("chat", "tweet")]
        unseen_h = length_matched_sample(human_rest, gpt)
    else:
        # unseen generator: ChatGPT answers from HC3 (Guo et al., 2023) vs the human answers to the same questions
        UNSEEN_NAME = "ChatGPT (HC3 answers)"
        hum_q, gpt_q = [], []
        for f in ["open_qa.jsonl", "reddit_eli5.jsonl"]:
            for line in open(D / "en/raw" / f, encoding="utf-8"):
                q = json.loads(line)
                for key, lab, dst in (("human_answers", 0, hum_q), ("chatgpt_answers", 1, gpt_q)):
                    for ans in q.get(key) or []:
                        ps = passages(ans, 15, 45)
                        if ps and english_ok(ps[0]):
                            dst.append({"text": ps[0], "label": lab, "source": "chatgpt (unseen)" if lab else "hc3_human", "style": "qa"})
        rng.shuffle(gpt_q)
        gpt = gpt_q[:1000]
        unseen_h = length_matched_sample(hum_q, gpt)
    unseen = [dict(x, label=0) for x in unseen_h] + gpt
    log("unseen test:", UNSEEN_NAME, len(gpt), "AI vs", len(unseen_h), "human")
else:
    # Hindi: IndicDetect (Kumar et al.). Human docs are shared by the three generator subsets; the
    # official Train / Test files have no overlap, so Test documents are used only for testing.
    IND = Path(args.indicdetect) / "Benchmark_Data/Task_Data"
    gen_of = {}
    for g in ["GPT-4.1", "DeepSeek_v3", "Qwen_Plus"]:
        for part in ["Train", "Test"]:
            for r in json.load(open(IND / f"Multi_Generator/Hindi/{g}/{part}.json", encoding="utf-8")):
                if r["label"] == "LLM":
                    gen_of[r["text"]] = g

    def doc_rows(path, n_ai_per_gen, human_chunks_per_doc):
        docs = json.load(open(path, encoding="utf-8"))
        rng.shuffle(docs)
        hum, ai_, per = [], [], Counter()
        for d in docs:
            ps = [p for p in passages(d["text"]) if hindi_ok(p)]
            if not ps:
                continue
            if d["label"] == "Human":
                for p in rng.sample(ps, min(human_chunks_per_doc, len(ps))):
                    hum.append({"text": p, "label": 0, "source": "indicdetect_human", "style": d["domain"]})
            else:
                g = gen_of.get(d["text"], "unknown")
                if per[g] < n_ai_per_gen:   # one passage per AI document
                    per[g] += 1
                    ai_.append({"text": rng.choice(ps), "label": 1, "source": g, "style": d["domain"]})
        return dedupe_filter(hum), dedupe_filter(ai_)

    h_tr, a_tr = doc_rows(IND / "In_Distribution/Hindi/Train.json", 800, 3)
    h_te, a_te = doc_rows(IND / "In_Distribution/Hindi/Test.json", 250, 2)
    tr_rows = [dict(x, label=0) for x in length_matched_sample(h_tr, a_tr)] + a_tr
    te_rows = [dict(x, label=0) for x in length_matched_sample(h_te, a_te)] + a_te
    rng.shuffle(tr_rows)
    split = stratified_split(tr_rows, cuts=(0.7, 0.82, 1.0))
    split["test"] = te_rows
    rows = tr_rows + te_rows
    log("Hindi passages", {k: len(v) for k, v in split.items()}, Counter(r["source"] for r in rows))
    # IndicDetect adversarial test sets: only the AI documents are attacked; the clean human test
    # passages are reused so each set is balanced.
    human_test = [r for r in te_rows if r["label"] == 0]
    for name, folder in [("misspell", "Misspelling_Attacks"), ("altspell", "Alternative_Spelling_Attacks"),
                         ("synonym", "Synonym_Swap_Attacks"), ("paraphrase", "Paraphase_Attacks")]:
        docs = [d for d in json.load(open(IND / f"Adverisal_Attacks/Hindi/{folder}/Test.json", encoding="utf-8")) if d["label"] == "LLM"]
        rng.shuffle(docs)
        att = []
        for d in docs:
            ps = [p for p in passages(d["text"]) if 6 <= len(words(p)) <= 80]
            if ps:
                att.append({"text": rng.choice(ps), "label": 1, "source": "attacked", "style": d["domain"]})
            if len(att) >= len(human_test):
                break
        EXTRA_ATTACK_SETS[name] = human_test + att
    unseen = []


def texts(rs):
    return [r["text"] for r in rs]


def labels(rs):
    return np.array([r["label"] for r in rs])


def augment(rs, frac=0.5):
    out = list(rs)
    names = list(ATTACKS)
    for r in rs:
        if rng.random() < frac:
            n = rng.choice(names)
            out.append(dict(r, text=ATTACKS[n](r["text"], random.Random(rng.random()))))
    return out


# ---------------------------------------------------------------- training
def fit_all(train_rows, valA_rows, augment_train=True):
    tr = augment(train_rows) if augment_train else train_rows
    va = augment(valA_rows) if augment_train else valA_rows
    ng = NgramModel().fit(texts(tr), labels(tr))
    Ftr = feature_matrix(texts(tr), lid)
    sc = StandardScaler().fit(Ftr)
    st = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(sc.transform(Ftr), labels(tr))
    Fva = feature_matrix(texts(va), lid)
    z = sc.transform(Fva)
    fus_in = np.column_stack([ng.logit(texts(va)), st.decision_function(z), z])
    fu = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(fus_in, labels(va))
    hm = Ftr[labels(tr) == 0]
    return ng, sc, st, fu, hm.mean(0), hm.std(0)


log("training proposed model (n-grams + code-mix style fusion, attack-augmented)")
ng, sc, st, fu, hmean, hstd = fit_all(split["train"], split["valA"])
pB = None
det = Detector(lid=lid, ngram=ng, scaler=sc, style_clf=st, fusion=fu, cal={}, human_feature_mean=hmean,
               human_feature_std=hstd)
pB = det.proba(texts(split["valB"]))
det.cal = {"p": pB.tolist(), "y": labels(split["valB"]).tolist()}

log("training baselines")
base = {
    "Word n-gram LR (baseline)": NgramModel(use_char=False).fit(texts(split["train"]), labels(split["train"])),
    "Char n-gram LR": NgramModel(use_word=False).fit(texts(split["train"]), labels(split["train"])),
}
Ftr_plain = feature_matrix(texts(split["train"]), lid)
sc_plain = StandardScaler().fit(Ftr_plain)
style_only = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(sc_plain.transform(Ftr_plain), labels(split["train"]))
ng_noaug = NgramModel().fit(texts(split["train"]), labels(split["train"]))


def model_scores(name, rs):
    T = texts(rs)
    if name in base:
        return 1 / (1 + np.exp(-base[name].logit(T)))
    if name == "Style features only":
        return style_only.predict_proba(sc_plain.transform(feature_matrix(T, lid)))[:, 1]
    if name == "Char+word n-grams (no augmentation)":
        return 1 / (1 + np.exp(-ng_noaug.logit(T)))
    if name == "HinglishGuard (proposed)":
        return det.proba(T)
    raise KeyError(name)


MODELS = ["Word n-gram LR (baseline)", "Char n-gram LR", "Style features only",
          "Char+word n-grams (no augmentation)", "HinglishGuard (proposed)"]


def metrics(y, p, boot=True):
    pred = (p >= 0.5).astype(int)
    m = {"n": int(len(y)), "accuracy": round(100 * accuracy_score(y, pred), 2),
         "macro_f1": round(100 * f1_score(y, pred, average="macro"), 2),
         "auroc": round(100 * roc_auc_score(y, p), 2) if len(set(y)) > 1 else None,
         "fpr_human": round(100 * float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), 2),
         "fnr_ai": round(100 * float(((pred == 0) & (y == 1)).sum() / max((y == 1).sum(), 1)), 2),
         "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist()}
    if boot:
        r = np.random.default_rng(0)
        fs = []
        for _ in range(300):
            i = r.integers(0, len(y), len(y))
            fs.append(f1_score(y[i], pred[i], average="macro"))
        m["macro_f1_ci95"] = [round(100 * float(np.percentile(fs, 2.5)), 2), round(100 * float(np.percentile(fs, 97.5)), 2)]
    return m


results = {"main": {}, "attacks": {}, "per_style": {}, "per_generator": {}, "leave_one_generator_out": {},
           "unseen_gpt4": {}, "selective": {}, "dataset": {}}
test = split["test"]
y_test = labels(test)
log("evaluating on clean test")
for m in MODELS:
    results["main"][m] = metrics(y_test, model_scores(m, test))
    log(m, results["main"][m]["macro_f1"], results["main"][m]["auroc"])

log("attacks")
for an, af in ATTACKS.items():
    # scenario 1: the edit is applied to every test text; scenario 2: only AI texts are edited (evasion)
    att_all = [dict(r, text=af(r["text"], random.Random(i))) for i, r in enumerate(test)]
    att_ai = [dict(r, text=af(r["text"], random.Random(i))) if r["label"] == 1 else r for i, r in enumerate(test)]
    results["attacks"][an] = {}
    for m in MODELS:
        results["attacks"][an][m] = {"all_texts": metrics(y_test, model_scores(m, att_all), boot=False),
                                     "ai_only": metrics(y_test, model_scores(m, att_ai), boot=False)}
    log(an, {m: results["attacks"][an][m]["ai_only"]["macro_f1"] for m in MODELS})
for an, rs in EXTRA_ATTACK_SETS.items():   # IndicDetect's own attacked test sets (AI texts attacked)
    ya = labels(rs)
    results["attacks"][an] = {m: {"ai_only": metrics(ya, model_scores(m, rs), boot=False)} for m in MODELS}
    log(an, {m: results["attacks"][an][m]["ai_only"]["macro_f1"] for m in MODELS})

p_prop = det.proba(texts(test))
for s in sorted({r["style"] for r in test}):
    idx = [i for i, r in enumerate(test) if r["style"] == s]
    results["per_style"][s] = metrics(y_test[idx], p_prop[idx], boot=False)
gens = sorted({r["source"] for r in test if r["label"] == 1})
for g in gens:
    idx = [i for i, r in enumerate(test) if r["label"] == 0 or r["source"] == g]
    results["per_generator"][g] = metrics(y_test[idx], p_prop[idx], boot=False)

if unseen:
    log("unseen generator:", UNSEEN_NAME)
    yu = labels(unseen)
    for m in MODELS:
        results["unseen_gpt4"][m] = metrics(yu, model_scores(m, unseen), boot=False)
    log({m: results["unseen_gpt4"][m]["auroc"] for m in MODELS})
results["unseen_name"] = UNSEEN_NAME
results["lang"] = LANG

log("leave-one-generator-out")
for g in (gens if len(gens) > 1 else []):
    tr = [r for r in split["train"] if r["label"] == 0 or r["source"] != g]
    va = [r for r in split["valA"] if r["label"] == 0 or r["source"] != g]
    # keep classes balanced: drop the human texts that were matched to the held-out generator's share
    n_ai = sum(r["label"] for r in tr)
    hum = [r for r in tr if r["label"] == 0][:n_ai]
    tr = hum + [r for r in tr if r["label"] == 1]
    g_ng, g_sc, g_st, g_fu, _, _ = fit_all(tr, va)
    g_det = Detector(lid=lid, ngram=g_ng, scaler=g_sc, style_clf=g_st, fusion=g_fu, cal={},
                     human_feature_mean=hmean, human_feature_std=hstd)
    te = [r for r in test if r["label"] == 0 or r["source"] == g]
    results["leave_one_generator_out"][g] = metrics(labels(te), g_det.proba(texts(te)), boot=False)
    log("held out", g, results["leave_one_generator_out"][g]["macro_f1"], results["leave_one_generator_out"][g]["auroc"])

log("selective prediction (Uncertain band)")
for a in [0.02, 0.05, 0.075, 0.1, 0.15]:
    t = det.tau(a)
    conf = np.maximum(p_prop, 1 - p_prop)
    keep = conf >= t
    err = float(((p_prop >= 0.5).astype(int) != y_test)[keep].mean()) if keep.any() else 0.0
    results["selective"][str(a)] = {"tau": t, "coverage": round(100 * float(keep.mean()), 2), "error_on_labelled": round(100 * err, 2)}
log(results["selective"])

results["dataset"] = {
    "human_sources": dict(Counter(r["source"] for r in rows if r["label"] == 0)),
    "ai_sources": dict(Counter(r["source"] for r in rows if r["label"] == 1)),
    "styles": dict(Counter(f'{r["style"]}/{"ai" if r["label"] else "human"}' for r in rows)),
    "splits": {k: len(v) for k, v in split.items()},
    "unseen_gpt4": len(unseen),
    "avg_words": {"human": round(float(np.mean([len(words(r["text"])) for r in rows if r["label"] == 0])), 1),
                  "ai": round(float(np.mean([len(words(r["text"])) for r in rows if r["label"] == 1])), 1)},
    "lid_words": lid.n_train_words,
}
fm = feature_matrix(texts(rows), lid)
yl = labels(rows)
from detector.codemix import FEATURE_NAMES, FEATURE_LABELS  # noqa: E402
results["feature_means"] = {FEATURE_LABELS[k]: {"human": round(float(fm[yl == 0, i].mean()), 3),
                                                 "ai": round(float(fm[yl == 1, i].mean()), 3)}
                            for i, k in enumerate(FEATURE_NAMES)}
det.meta = {"trained": time.strftime("%Y-%m-%d"), "lang": LANG, "n_train": len(split["train"]), "generators": gens,
            "baseline": base["Word n-gram LR (baseline)"]}
joblib.dump(det, OUT / "detector.joblib", compress=3)
json.dump(results, open(OUT / "metrics.json", "w"), indent=2)
json.dump({"test": test, "unseen": unseen[:200]}, open(OUT / "test_split.json", "w"), ensure_ascii=False)
json.dump({"split": split, "unseen": unseen, "extra_attacks": EXTRA_ATTACK_SETS}, open(D / ("splits_full.json" if LANG == "hinglish" else f"splits_full_{LANG}.json"), "w"), ensure_ascii=False)
log("saved", OUT)
