"""Streamlit demo: sentence-level Human / AI / Uncertain detection for Hindi text."""
import html
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from detector import model as _model  # noqa: E402,F401  (needed to unpickle the Detector)

st.set_page_config(page_title="Hindi AI-Text Detector", page_icon="🔎", layout="wide")

COLORS = {"AI": "#fde2e1", "Human": "#dff3e4", "Uncertain": "#fff4cc"}
BORDER = {"AI": "#d9534f", "Human": "#2e8b57", "Uncertain": "#c9a400"}


@st.cache_resource(show_spinner="Loading the detector...")
def load_detector():
    det = joblib.load(ROOT / "models/detector.joblib")
    det.neighbours(det.vectorizer.transform(["नमस्ते"]), 1)  # build the evidence index once
    return det


@st.cache_data
def load_examples():
    p = ROOT / "models/examples.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else {}


det = load_detector()
examples = load_examples()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    alpha = st.slider("Allowed error rate (α)", 0.01, 0.30, 0.10, 0.01,
                      help="Split-conformal setting. Lower α = fewer wrong labels but more 'Uncertain'.")
    k = st.slider("Similar examples to retrieve (k)", 5, 25, 10)
    st.divider()
    st.caption("Major project demo · Detecting AI-written sentences in Hindi text. "
               "Base paper: IndicDetect (Findings of EMNLP 2026). This build uses a lightweight "
               "CPU model so it can run on free hosting; the XLM-R version is the next step.")

st.title("🔎 Which sentences were written by AI?")
st.write("Paste Hindi text. Each sentence is labelled **Human**, **AI** or **Uncertain**, with the "
         "evidence behind the label, and the detector checks whether the text was edited to fool it.")

tab_run, tab_results, tab_how = st.tabs(["Analyze text", "Benchmark results", "How it works"])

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
    text = st.text_area("Text", key="text", height=200, placeholder="यहाँ हिंदी पाठ चिपकाएँ…")

    if st.button("Analyze", type="primary") and text.strip():
        res = det.analyze(text, alpha=alpha, k=k)
        s = res["summary"]
        if not res["sentences"]:
            st.warning("No sentences found.")
            st.stop()
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Sentences", s["n"])
        c2.metric("AI", s["ai"])
        c3.metric("Human", s["human"])
        c4.metric("Uncertain", s["uncertain"])
        c5.metric("Edit / attack check", "Edited" if s["regime"] == "edited" else "Clean",
                  f"{100*s['edit_prob']:.0f}% edit score", delta_color="off")
        st.info(f"**Summary:** {s['ai']} of {s['n']} sentences labelled AI, {s['uncertain']} uncertain. "
                f"Whole-document score {s['doc_score']:.2f} → **{s['doc_label']}** "
                f"(thresholds tuned for {s['regime']} text).")
        if s["script"]["latin"] > 0.5:
            st.warning("Most of this text is in Roman script. The model was trained on Devanagari Hindi only, "
                       "so Roman-script sentences are marked Uncertain instead of guessed.")

        st.subheader("Highlighted text")
        spans = []
        for r in res["sentences"]:
            tip = f"{r['label']} · P(AI) = {r['p_ai']:.2f}"
            spans.append(
                f"<span title='{html.escape(tip)}' style='background:{COLORS[r['label']]};"
                f"border-bottom:3px solid {BORDER[r['label']]};padding:2px 3px;line-height:2.1'>"
                f"{html.escape(r['sentence'])}</span>")
        st.markdown("<div style='font-size:1.08rem'>" + " ".join(spans) + "</div>", unsafe_allow_html=True)
        st.caption("🟥 AI   🟩 Human   🟨 Uncertain  (hover a sentence for its score)")

        st.subheader("Evidence for each sentence")
        for i, r in enumerate(res["sentences"], 1):
            head = f"{i}. {r['label']} · P(AI) {r['p_ai']:.2f} · {r['neighbours_ai']} of {r['k']} similar sentences are AI"
            with st.expander(head):
                st.write(r["sentence"])
                if r["note"]:
                    st.warning(r["note"])
                a, b = st.columns(2)
                a.markdown("**Pushes towards AI:** " + (", ".join(f"`{t}`" for t in r["ai_terms"]) or "—"))
                b.markdown("**Pushes towards Human:** " + (", ".join(f"`{t}`" for t in r["human_terms"]) or "—"))
                st.markdown("**Most similar known sentences** (from the IndicDetect training data):")
                for ex, lab, sim in r["examples"]:
                    st.markdown(f"- *{lab}* (similarity {sim:.2f}): {ex[:220]}")

        df = pd.DataFrame([{k_: r[k_] for k_ in ("sentence", "label", "p_ai", "neighbours_ai")}
                           for r in res["sentences"]])
        st.download_button("Download report (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           "ai_text_report.csv", "text/csv")

# ---------------------------------------------------------------- results
with tab_results:
    r = det.meta.get("results", {})
    st.subheader("Document level, official IndicDetect Hindi test files")
    st.write("Baseline = the same model trained on clean text with a fixed 0.5 threshold. "
             "Ours = attack-aware training, sentence tagger, attack gate and per-regime thresholds. "
             f"{next(iter(r.get('doc_level', {}).values()), {}).get('n_docs', '')} documents sampled per test set.")
    if r.get("doc_level"):
        d = pd.DataFrame(r["doc_level"]).T[["baseline_auroc", "baseline_macro_f1", "ours_auroc",
                                             "ours_macro_f1", "gate_fired"]]
        d.columns = ["Baseline AUROC", "Baseline macro-F1", "Ours AUROC", "Ours macro-F1", "Gate fired"]
        st.dataframe(d, width="stretch")
    st.subheader("Sentence level, stitched mixed documents (α = 0.1)")
    if r.get("sentence_level"):
        d = pd.DataFrame(r["sentence_level"]).T
        d.columns = [c.replace("_", " ") for c in d.columns]
        st.dataframe(d, width="stretch")
    st.caption(r.get("notes", ""))
    st.caption("For reference, the base paper reports XLM-R-Large macro-F1 of about 20 under misspelling, "
               "alternative spelling and synonym-swap attacks while AUROC stays above 97 (Devalla et al., 2026, Table 19).")

# ---------------------------------------------------------------- how it works
with tab_how:
    st.markdown("""
**Pipeline**

1. **Split** the text into sentences (danda `।`, `?`, `!`, line breaks). The misspelling attack deletes the
   danda after verbs like *है*, so long unpunctuated runs are re-split after sentence-final verbs.
2. **Sentence classifier**: character 2–4-gram and word 1–2-gram TF-IDF features with logistic regression.
   Trained on the IndicDetect Hindi training split **plus attacked copies** of every training document
   (misspelling, alternative spelling, synonym swap, whitespace, function-word deletion), so edits are seen in training.
3. **Context tagger**: each sentence's score is combined with its neighbours' and the document average. It is
   trained on *stitched* documents (human text with a block of AI sentences inside), so it learns to find AI
   sentences inside human text rather than copy the document label. In the full project this becomes the BiLSTM tagger over XLM-R.
4. **Attack gate**: a small classifier on out-of-vocabulary rate, known-misspelling rate, function-word rate,
   extra spaces and missing dandas decides whether the text looks *edited*. Clean and edited text get separate calibration.
5. **Uncertain band (split conformal prediction)**: class-conditional (Mondrian) conformal calibration on held-out
   stitched documents. A sentence gets a label only when exactly one label passes at error rate α, otherwise it is **Uncertain**.
   The guarantee assumes calibration and test data are exchangeable, so it is approximate on new kinds of text.
6. **Evidence**: the most similar sentences from the training data (cosine similarity on the same features) and
   the n-grams that pushed the score up or down.

**Limits of this demo build**: no LLM-predictability signal (Binoculars / Fast-DetectGPT need a GPU),
Devanagari only, and trained on four domains (news, academic, creative, movie reviews).

**References**
- B. G. Devalla et al., "IndicDetect: Evaluating cross-lingual LLM-generated text detection for Hindi, Telugu, and Tamil," Findings of EMNLP, 2026.
- V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005 (conformal prediction).
- A. N. Angelopoulos, S. Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification," arXiv:2107.07511, 2021.
- R. Koike et al., "ExaGPT: Example-based machine-generated text detection for human interpretability," Findings of ACL, 2026.
- L. Dugan et al., "RAID: A shared benchmark for robust evaluation of machine-generated text detectors," ACL, 2024.
""")
