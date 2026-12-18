"""Streamlit demo: sentence-level Human / AI / Uncertain detection for Hindi text."""
import difflib
import html
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from detector import model as _model  # noqa: E402,F401  (needed to unpickle the Detector)
from detector.attacks import Attacker  # noqa: E402

st.set_page_config(page_title="Hindi AI-Text Detector", page_icon="🔎", layout="wide")

COLORS = {"AI": "#fde2e1", "Human": "#dff3e4", "Uncertain": "#fff4cc"}
BORDER = {"AI": "#d9534f", "Human": "#2e8b57", "Uncertain": "#c9a400"}
VARIANT_NAMES = {"baseline": "Baseline (clean training)", "augmented": "+ Attack-aware training",
                 "tagger": "+ Context tagger", "full": "+ Attack gate (full system)"}
VARIANT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4
ATTACKS = {"Misspelling": "misspelling", "Alternative spelling": "alternative_spelling",
           "Synonym swap": "synonym_swap", "Extra whitespace": "whitespace",
           "Function-word deletion (perturbation)": "perturbation"}


@st.cache_resource(show_spinner="Loading the detector (first load after sleep takes about a minute)...")
def load_detector():
    det = joblib.load(ROOT / "models/detector.joblib")
    det._bank()
    return det


@st.cache_data
def load_json(name):
    p = ROOT / name
    return json.loads(p.read_text("utf-8")) if p.exists() else {}


det = load_detector()
examples = load_json("models/examples.json")
gen = load_json("results/generalisation.json")
res = det.meta.get("results", {})


def highlight(rows):
    spans = []
    for r in rows:
        tip = f"{r['label']} · P(AI) = {r['p_ai']:.2f}"
        spans.append(f"<span title='{html.escape(tip)}' style='background:{COLORS[r['label']]};"
                     f"border-bottom:3px solid {BORDER[r['label']]};padding:2px 3px;line-height:2.1'>"
                     f"{html.escape(r['sentence'])}</span>")
    return "<div style='font-size:1.05rem'>" + " ".join(spans) + "</div>"


def summary_metrics(s, baseline=False):
    c = st.columns(5)
    c[0].metric("Sentences", s["n"])
    c[1].metric("AI", s["ai"])
    c[2].metric("Human", s["human"])
    c[3].metric("Uncertain", s["uncertain"])
    if baseline:
        c[4].metric("Edit / attack check", "—")
    else:
        c[4].metric("Edit / attack check", "Edited" if s["regime"] == "edited" else "Clean",
                    f"{100*s['edit_prob']:.0f}% edit score", delta_color="off")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    alpha = st.slider("Allowed error rate (α)", 0.01, 0.20, 0.02, 0.01,
                      help="The detector only labels a sentence when, on held-out data, the error rate among "
                           "labelled sentences is certified to stay below α (with 90% confidence). "
                           "Lower α = fewer mistakes, more 'Uncertain'.")
    k = st.slider("Similar examples to retrieve (k)", 5, 25, 10)
    compare = st.toggle("Compare with the baseline detector", value=False)
    st.divider()
    st.caption("Major project demo · Detecting AI-written sentences in Hindi text. Base paper: IndicDetect "
               "(Findings of EMNLP 2026). Lightweight CPU model so it runs on free hosting; the XLM-R "
               "version is the planned next step.")

st.title("🔎 Which sentences were written by AI?")
st.write("Paste Hindi text. Each sentence is labelled **Human**, **AI** or **Uncertain**, with the evidence behind "
         "the label. The detector also checks whether the text was edited to fool it, and says so when the "
         "writing style is unlike anything it was trained on.")

tab_run, tab_lab, tab_results, tab_gen, tab_how = st.tabs(
    ["Analyze text", "Attack lab", "Benchmark results", "Generalisation", "How it works"])

# ---------------------------------------------------------------- analyze
with tab_run:
    if "text" not in st.session_state:
        st.session_state.text = ""
    if examples:
        st.write("Try an example:")
        cols = st.columns(len(examples))
        for c, (name, txt) in zip(cols, examples.items()):
            if c.button(name, width="stretch"):
                st.session_state.text = txt
    up = st.file_uploader("…or upload a .txt file", type=["txt"])
    if up is not None:
        st.session_state.text = up.read().decode("utf-8", errors="ignore")
    text = st.text_area("Text", key="text", height=180, placeholder="यहाँ हिंदी पाठ चिपकाएँ…")

    if st.button("Analyze", type="primary") and text.strip():
        out = det.analyze(text, alpha=alpha, k=k)
        s = out["summary"]
        if not out["sentences"]:
            st.warning("No sentences found.")
            st.stop()
        summary_metrics(s)
        st.info(f"**Summary:** {s['ai']} of {s['n']} sentences labelled AI, {s['uncertain']} uncertain. "
                f"Whole-document score {s['doc_score']:.2f} → **{s['doc_label']}** (thresholds tuned for "
                f"{s['regime']} text). A sentence is labelled only if its confidence ≥ {min(s['tau'],1):.2f}.")
        if s["unfamiliar"]:
            st.warning(f"{s['unfamiliar']} sentence(s) look unlike anything in the training data (news, academic, "
                       "creative, movie reviews). They are marked Uncertain instead of guessed.")
        if s["script"]["latin"] > 0.5:
            st.warning("Most of this text is in Roman script. The model was trained on Devanagari Hindi only.")

        if compare:
            b = det.analyze(text, k=k, use_baseline=True)
            l, r = st.columns(2)
            with l:
                st.markdown("**Ours (full system)**")
                st.markdown(highlight(out["sentences"]), unsafe_allow_html=True)
            with r:
                st.markdown("**Baseline (clean training, fixed 0.5 threshold, no abstention)**")
                st.markdown(highlight(b["sentences"]), unsafe_allow_html=True)
                st.caption(f"Baseline: {b['summary']['ai']} AI, {b['summary']['human']} Human, "
                           f"document score {b['summary']['doc_score']:.2f} → {b['summary']['doc_label']}")
        else:
            st.subheader("Highlighted text")
            st.markdown(highlight(out["sentences"]), unsafe_allow_html=True)
        st.caption("🟥 AI   🟩 Human   🟨 Uncertain  (hover a sentence for its score)")

        st.subheader("Evidence for each sentence")
        for i, r in enumerate(out["sentences"], 1):
            head = (f"{i}. {r['label']} · P(AI) {r['p_ai']:.2f} · "
                    f"{r['neighbours_ai']} of {r['k']} similar sentences are AI")
            with st.expander(head):
                st.write(r["sentence"])
                if r["note"]:
                    st.warning(r["note"])
                a, b2 = st.columns(2)
                a.markdown("**Words pushing towards AI:** " + (", ".join(f"`{t}`" for t in r["ai_terms"]) or "—"))
                b2.markdown("**Words pushing towards Human:** " + (", ".join(f"`{t}`" for t in r["human_terms"]) or "—"))
                st.markdown("**Most similar known sentences** (IndicDetect training data):")
                for ex, lab, sim in r["examples"]:
                    st.markdown(f"- *{lab}* (similarity {sim:.2f}): {ex[:220]}")

        df = pd.DataFrame([{c: r[c] for c in ("sentence", "label", "p_ai", "neighbours_ai", "note")}
                           for r in out["sentences"]])
        st.download_button("Download report (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           "ai_text_report.csv", "text/csv")

# ---------------------------------------------------------------- attack lab
with tab_lab:
    st.write("Apply one of the IndicDetect attacks to a text and see how the baseline and our detector react. "
             "This is the core problem of the project: small edits break a detector's decisions.")
    lab_src = st.selectbox("Start from", list(examples) or ["(type your own)"], index=1 if len(examples) > 1 else 0)
    lab_text = st.text_area("Text to attack", examples.get(lab_src, ""), height=140, key="lab_text")
    c1, c2 = st.columns(2)
    attack = c1.selectbox("Attack", list(ATTACKS))
    seed = c2.number_input("Random seed", 0, 999, 1)
    if st.button("Run attack", type="primary") and lab_text.strip() and det.attack_dicts:
        atk = Attacker(dicts=det.attack_dicts, seed=int(seed))
        attacked = getattr(atk, ATTACKS[attack])(lab_text)
        a_words, b_words = lab_text.split(), attacked.split()
        sm = difflib.SequenceMatcher(None, a_words, b_words)
        changed = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
        st.markdown(f"**Attacked text** ({changed} of {len(a_words)} words changed):")
        diff_html = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            seg = " ".join(b_words[j1:j2])
            diff_html.append(html.escape(seg) if op == "equal" else
                             f"<mark style='background:#ffd8a8'>{html.escape(seg)}</mark>")
        if attack == "Extra whitespace":
            st.code(attacked[:600])
        else:
            st.markdown(" ".join(diff_html), unsafe_allow_html=True)
        rows = []
        for name, t in (("Original", lab_text), ("Attacked", attacked)):
            o = det.analyze(t, alpha=alpha, k=5)["summary"]
            b = det.analyze(t, k=5, use_baseline=True)["summary"]
            rows.append({"Text": name, "Baseline: doc score": round(b["doc_score"], 3), "Baseline: verdict": b["doc_label"],
                         "Ours: doc score": round(o["doc_score"], 3), "Ours: verdict": o["doc_label"],
                         "Ours: gate": o["regime"], "Ours: AI / Human / Uncertain": f"{o['ai']} / {o['human']} / {o['uncertain']}"})
        st.dataframe(pd.DataFrame(rows).set_index("Text"), width="stretch")
        st.caption("On the misspelling attack the baseline's scores drop towards 'Human'; the attack-aware model "
                   "and the gate keep the verdict. The whitespace attack is undone by text normalisation.")

# ---------------------------------------------------------------- results
with tab_results:
    st.subheader("Ablation: what each component adds (document level)")
    st.caption(res.get("notes", ""))
    if res.get("doc_level"):
        recs = []
        for ts, v in res["doc_level"].items():
            for var, m in v.items():
                recs.append({"Test set": ts, "Variant": VARIANT_NAMES[var], "Macro-F1": m["macro_f1"],
                             "AUROC": m["auroc"], "False AI on human docs": m["false_ai_on_human"]})
        df = pd.DataFrame(recs)
        order = list(VARIANT_NAMES.values())
        chart = alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Variant:N", sort=order, axis=None),
            y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[50, 100]), title="Macro-F1 (%)"),
            color=alt.Color("Variant:N", sort=order, scale=alt.Scale(domain=order, range=VARIANT_COLORS),
                            legend=alt.Legend(orient="top", title=None)),
            column=alt.Column("Test set:N", title=None, header=alt.Header(labelAngle=0, labelFontSize=11)),
            tooltip=["Test set", "Variant", "Macro-F1", "AUROC", "False AI on human docs"],
        ).properties(width=85, height=220)
        st.altair_chart(chart)
        piv = df.pivot(index="Test set", columns="Variant", values="Macro-F1")[order]
        st.dataframe(piv, width="stretch")

    st.subheader("Sentence level on mixed documents")
    if res.get("sentence_level"):
        recs, curve = [], []
        for ts, v in res["sentence_level"].items():
            recs.append({"Test set": ts, "Sentences": v["n_sentences"],
                         "Baseline F1": v["forced_f1"]["baseline"], "+ Attack-aware F1": v["forced_f1"]["augmented"],
                         "+ Tagger F1": v["forced_f1"]["tagger"],
                         "Coverage at α=0.05": v["selective"]["0.05"]["coverage"],
                         "Error on decided at α=0.05": v["selective"]["0.05"]["error_on_decided"]})
            for a_, m in v["selective"].items():
                curve.append({"Test set": ts, "α": float(a_), "Coverage": m["coverage"], "Error": m["error_on_decided"]})
        st.dataframe(pd.DataFrame(recs).set_index("Test set"), width="stretch")
        st.markdown("**Coverage vs allowed error**: how many sentences get a label at each α "
                    "(the rest are Uncertain). Measured error stays under α.")
        cdf = pd.DataFrame(curve)
        line = alt.Chart(cdf).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
            x=alt.X("α:Q", title="Allowed error rate α"), y=alt.Y("Coverage:Q", scale=alt.Scale(domain=[0.5, 1])),
            color=alt.Color("Test set:N", legend=alt.Legend(orient="top", title=None),
                            scale=alt.Scale(range=VARIANT_COLORS + ["#ee7fac"])),
            tooltip=["Test set", "α", "Coverage", "Error"]).properties(height=260)
        st.altair_chart(line, width="stretch")
    st.caption("Reference: the base paper reports XLM-R-Large macro-F1 of about 20 under misspelling, alternative "
               "spelling and synonym swap while AUROC stays above 97 (Devalla et al., 2026, Table 19). Our numbers "
               "are for a different (n-gram) model and are not directly comparable.")

# ---------------------------------------------------------------- generalisation
with tab_gen:
    if not gen:
        st.info("Generalisation results not available.")
    else:
        st.subheader("Leave-one-domain-out")
        st.write("Train on three domains, test on the fourth, never-seen domain. This is the situation of a "
                 "teacher pasting a type of essay the model has never seen.")
        rows = []
        for dom, v in gen["leave_one_domain_out"].items():
            for part, m in v.items():
                rows.append({"Held-out domain": dom, "Tested on": part.replace("_", " "), **m})
        st.dataframe(pd.DataFrame(rows).set_index(["Held-out domain", "Tested on"]), width="stretch")
        st.subheader("Cross-generator")
        st.write("Train on texts from one LLM, test on each of the three LLMs.")
        rows = [{"Trained on": g, "Tested on": h, **m} for g, v in gen["cross_generator"].items() for h, m in v.items()]
        gdf = pd.DataFrame(rows)
        heat = alt.Chart(gdf).mark_rect().encode(
            x=alt.X("Tested on:N"), y=alt.Y("Trained on:N"),
            color=alt.Color("doc_macro_f1:Q", title="Doc macro-F1", scale=alt.Scale(scheme="blues", domain=[50, 100])),
            tooltip=["Trained on", "Tested on", "doc_macro_f1", "doc_auroc", "sentence_f1"]).properties(height=220)
        text = heat.mark_text(fontSize=14).encode(text=alt.Text("doc_macro_f1:Q", format=".1f"),
                                                  color=alt.value("#191919"))
        st.altair_chart(heat + text, width="stretch")
        st.dataframe(gdf.set_index(["Trained on", "Tested on"]), width="stretch")

# ---------------------------------------------------------------- how it works
with tab_how:
    st.markdown("""
**Pipeline**

1. **Split** the text into sentences (danda `।`, `?`, `!`, line breaks). The misspelling attack deletes the danda
   after verbs like *है*, so long unpunctuated runs are re-split after sentence-final verbs. Markdown left by chatbots
   (`**bold**`, bullets) is removed so the model cannot use it as a shortcut.
2. **Sentence classifier**: character 2–4-gram and word 1–2-gram TF-IDF features with logistic regression, trained on
   the IndicDetect Hindi training split **plus an attacked copy of every training document** (misspelling, alternative
   spelling, synonym swap, whitespace, function-word deletion), applied to *both* human and AI text so that
   "misspelled" is never a shortcut for "AI".
3. **Context tagger**: each sentence's score is combined with its neighbours' scores and the document average,
   trained on *stitched* documents (human text with a block of AI sentences inside).
4. **Attack gate**: a small classifier on out-of-vocabulary rate, known-misspelling rate, function-word rate, extra
   spaces and missing dandas decides whether the text looks *edited*. Clean and edited text get separate calibration.
5. **Risk-controlled "Uncertain"**: a sentence is labelled only when its confidence passes a threshold chosen with
   *Learn-then-Test*, so that the error rate among labelled sentences is ≤ α with 90% confidence on held-out data.
6. **Unfamiliar-text check**: if a sentence's closest training sentence is less similar than 98% of held-out
   in-distribution sentences, it is marked Uncertain (nearest-neighbour out-of-distribution detection).
7. **Evidence**: the most similar training sentences and the words that pushed the score up or down.

**Limits of this demo build**: no LLM-predictability signal (Binoculars / Fast-DetectGPT need a GPU), Devanagari only,
four domains (news, academic, creative, movie reviews) and three generators (GPT-4.1, Qwen-Plus, DeepSeek-v3.2).

**References**
- B. G. Devalla et al., "IndicDetect: Evaluating cross-lingual LLM-generated text detection for Hindi, Telugu, and Tamil," Findings of EMNLP, 2026.
- A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei, "Learn then Test: Calibrating predictive algorithms to achieve risk control," arXiv:2110.01052, 2021.
- Y. Geifman, R. El-Yaniv, "Selective classification for deep neural networks," NeurIPS, 2017.
- Y. Sun, Y. Ming, X. Zhu, Y. Li, "Out-of-distribution detection with deep nearest neighbors," ICML, 2022.
- R. Koike et al., "ExaGPT: Example-based machine-generated text detection for human interpretability," Findings of ACL, 2026.
- L. Dugan et al., "RAID: A shared benchmark for robust evaluation of machine-generated text detectors," ACL, 2024.
- J. Wu et al., "A survey on LLM-generated text detection," Computational Linguistics, 51(1), 2025.
""")
