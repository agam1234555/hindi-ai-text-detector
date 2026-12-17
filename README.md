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
| Uncertain band | class-conditional split conformal prediction (prediction sets: both labels = Uncertain), separate calibration for clean / edited text | same |
| Evidence | nearest training sentences (cosine) + top n-grams | FAISS over XLM-R embeddings |
| LLM predictability | not included (needs GPU) | Binoculars / Fast-DetectGPT score |

## App features

- **Analyze text**: sentence highlighting, per-sentence evidence, baseline comparison, CSV and printable HTML report.
- **Attack lab**: apply an edit the model never saw in training (typing mistakes, nukta removal, zero-width
  characters, `|` for danda, removed dandas, spoken fillers) and compare the baseline with our detector.
- **Batch check**: many `.txt` files or one `.csv` with a `text` column; one row per document.
- **Benchmark results**: attack results, ablation, conformal coverage by α, unseen attacks, cross-domain and
  cross-generator generalization, unseen-generator probe, speed.

## Evaluation added in this version

- **Ablation** of each component (attack-aware training, tagger, tuned threshold, attack gate).
- **Conformal coverage** at α = 0.005 … 0.1: does the true label stay in the prediction set ≥ 1 − α of the time?
- **Unseen attacks** (`detector/noise.py`), never used in training.
- **Generalization** with the IndicDetect Multi_Domain and Multi_Generator splits (train on one, test on the others).
- **Unseen-generator probe** (`data/unseen_generator_probe.json`): AI paragraphs from a model not in IndicDetect,
  in genres outside the training data (school essays, letters, speeches).

Results on the official IndicDetect Hindi test files are in `models/metrics.json` and in the app's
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
```

## Deploy

`render.yaml` deploys the app as a free Render web service. Streamlit Community Cloud and Hugging Face
Spaces also work with `app.py` as the entry point.

## Data note

The IndicDetect data and attack dictionaries are not redistributed here; `train.py` reads them from a clone
of the official repository. The model file contains 15,000 training sentences used as retrieval evidence and the
example texts come from the official test split.
