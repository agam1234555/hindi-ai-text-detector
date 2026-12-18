# Detecting AI-Written Sentences in Hindi Text

Major project demo. Each sentence of a Hindi document is labelled **Human**, **AI** or **Uncertain**, with
evidence (similar known sentences and the n-grams behind the score), and an attack gate checks whether the
text was edited to fool the detector.

Base paper: B. G. Devalla et al., *IndicDetect: Evaluating cross-lingual LLM-generated text detection for
Hindi, Telugu, and Tamil*, Findings of EMNLP 2026 ([code and data](https://github.com/NLP2CT/IndicDetect)).

## What is in this build

| Proposal component | This demo build (CPU, free hosting) | Planned full version |
|---|---|---|
| Sentence encoder | char 2–4-gram + word 1–2-gram TF-IDF, logistic regression | XLM-R |
| Tagger | context features (own, previous, next, document score), trained on stitched mixed documents | BiLSTM over XLM-R |
| Attack-aware training | every training document also seen after a random IndicDetect attack (both classes) | same + humanized text |
| Attack gate | OOV rate, known misspellings, function words, extra spaces, missing dandas | same + learned |
| Uncertain band | risk-controlled abstention (Learn-then-Test, error ≤ α with 90% confidence), separate calibration for clean / edited text, plus a nearest-neighbour "unfamiliar text" check | same |
| Evidence | nearest training sentences (cosine) + top n-grams | FAISS over XLM-R embeddings |
| LLM predictability | not included (needs GPU) | Binoculars / Fast-DetectGPT score |

Results on the official IndicDetect Hindi test files (with an ablation of each component) are in `models/metrics.json`, generalisation results in `results/generalisation.json`, and in the app's
*Benchmark results* tab. They are produced by `train.py`; nothing is hand-entered.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/NLP2CT/IndicDetect
python train.py --indicdetect IndicDetect --out models      # about 6 minutes on 4 CPU cores
python make_examples.py IndicDetect models
python experiments.py --indicdetect IndicDetect          # leave-one-domain-out + cross-generator, ~25 min
```

## Deploy

`render.yaml` deploys the app as a free Render web service. Streamlit Community Cloud and Hugging Face
Spaces also work with `app.py` as the entry point.

## Data note

The IndicDetect data and attack dictionaries are not redistributed here; `train.py` reads them from a clone
of the official repository. The model file contains 15,000 training sentences used as retrieval evidence and the
example texts come from the official test split.
