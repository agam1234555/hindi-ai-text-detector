# HinglishGuard

[![Test and deploy](https://github.com/agam1234555/hindi-ai-text-detector/actions/workflows/pages.yml/badge.svg)](https://github.com/agam1234555/hindi-ai-text-detector/actions/workflows/pages.yml)

Finds AI-written text in **Hinglish**: Hindi typed in English letters and mixed with English, the way people in India text and tweet. It labels each sentence **AI**, **Human** or **Uncertain**, and shows which words gave it away.

**[Open the live demo](https://agam1234555.github.io/hindi-ai-text-detector/)**. It runs fully in your browser, so your text is not sent anywhere.

![HinglishGuard checking a message, sentence by sentence](assets/detect.png)

**Stack:** Python 3.13, scikit-learn, FastAPI, plain JavaScript, pytest, GitHub Actions, live demo on GitHub Pages. MuRIL and HingBERT as baselines. 9 tests.

## Contents

1. [Why](#1-why)
2. [What it does](#2-what-it-does)
3. [Results](#3-results)
4. [How it works](#4-how-it-works)
5. [Run locally](#5-run-locally)
6. [Project layout](#6-project-layout)
7. [Tests](#7-tests)
8. [Reproduce training](#8-reproduce-training)
9. [Limitations](#9-limitations)
10. [Roadmap](#10-roadmap)
11. [Interview cheat sheet](#11-interview-cheat-sheet)
12. [References](#12-references)

## 1. Why

Most AI-text detectors are built for clean English. Hinglish has no fixed spelling (*nahi*, *nhi*, *nai*), switches language mid-sentence, and is easy to disguise with chat short forms. I built a matched dataset for it and tested what survives those edits.

## 2. What it does

- **Detect.** Scores every sentence, tags each word as Hindi or English, and highlights the words behind the score.
- **Attack lab.** Edits AI text the way people try to hide it, then compares the detector with a simple word-based one.
- **Batch check.** Up to 500 texts from a `.txt` or `.csv` file.
- **Results.** Every number below, with charts.

| Word influence | Attack lab |
|---|---|
| ![Words coloured by how far they pushed the score](assets/words.png) | ![AI text rewritten with chat short forms and scored again](assets/attack.png) |

## 3. Results

Test set: 589 texts the model never saw. "AI missed" is the share of AI texts called human, so lower is better.

| Detector | Accuracy | AI missed | AI missed after chat short forms |
|---|---:|---:|---:|
| Word n-grams | 88.5% | 12.5% | 45.4% |
| Character n-grams | 91.0% | 8.8% | 29.8% |
| **HinglishGuard** | **91.0%** | **8.5%** | **14.9%** |

- **On clean text it only ties** with character n-grams. The gain is in robustness: it misses half as many disguised texts.
- **It wrongly flags 9.5% of human texts.** That is too high to accuse anyone on.
- **New AI models are harder.** With Llama 3.2 or Qwen 2.5 held out of training, accuracy falls to 82.9% and 81.4%, and it misses 37% and 47% of that model's text.
- **Removing case and punctuation still hurts.** Misses rise to 16.6%, and the word baseline does better there (12.2%).
- **Saying "Uncertain" works.** At the strictest setting it labels 61% of texts and gets 0.8% of those wrong.

It also beats fine-tuned MuRIL (83.7 macro-F1) and slightly beats HingBERT (90.0) on the clean test, against 91.0 here. All figures are in [`models/metrics.json`](models/metrics.json).

## 4. How it works

```mermaid
flowchart LR
  T[Text] --> C[Clean and split<br/>into sentences]
  C --> N[Character and word<br/>n-grams]
  C --> L[Hindi / English<br/>word tagger]
  L --> S[16 style features<br/>code-mixing, short forms,<br/>punctuation]
  N --> F[Fusion<br/>logistic regression]
  S --> F
  F --> R[Risk control] --> O[AI / Human / Uncertain]
```

1. **Matched data.** 1,949 human texts from three public corpora, and 1,949 from Llama 3.2 3B, Qwen 2.5 3B and Gemma 3 4B. The AI texts were prompted with real examples of the same type and topic, and lengths match (13.8 and 14.1 words), so length cannot give the answer away.
2. **Code-mixing features.** The word tagger gives the Code-Mixing Index [1] and the rate of language switches. Short forms, dropped vowels and punctuation habits make up the rest.
3. **Training on edited copies.** The model sees short forms, missing punctuation and typos during training.
4. **Honest abstention.** Learn-then-Test [2] picks the confidence needed to keep errors under the chosen limit.

### The browser demo

`web/build.py` exports the trained model to about 2.7 MB (1.2 MB when compressed), and `web/detector.js` repeats the Python maths in JavaScript. A test runs both on 798 texts and fails if any score differs by more than 0.00001.

## 5. Run locally

Python 3.13. No keys or accounts.

```bash
git clone https://github.com/agam1234555/hindi-ai-text-detector.git
cd hindi-ai-text-detector
pip install -r requirements.txt
uvicorn app.main:app --reload      # http://localhost:8000
```

To build the browser version instead: `python web/build.py`, then serve `dist-web/` with any static server.

## 6. Project layout

| Path | What it is |
|---|---|
| `detector/text.py` | cleaning, tokenising, sentence splitting |
| `detector/codemix.py` | Hindi/English word tagger and style features |
| `detector/model.py` | n-gram model, fusion, risk control, `analyze()` |
| `detector/attacks.py` | the three evasion edits |
| `app/` | FastAPI backend and the web UI |
| `web/` | browser version: model export, JavaScript detector, API stand-in |
| `train.py`, `finetune.py`, `zeroshot.py` | the model, the transformer baselines, the zero-shot baselines |
| `merge_results.py`, `make_examples.py` | combine the results, pick demo examples |
| `tests/` | API tests and the Python/JavaScript comparison |

## 7. Tests

```bash
pip install pytest httpx
python -m pytest        # the comparison test also needs Node.js
```

They run on every push before the demo is deployed.

## 8. Reproduce training
The AI-generated texts made for this project are included in `data/gen_*.jsonl`. The human corpora are public but not copied here; clone them into `data/raw/`:

```bash
cd data && mkdir -p raw && cd raw
git clone https://github.com/Mohitasudani/Sentimix-hinglish Mohitasudani_Sentimix-hinglish
git clone https://github.com/piyushmakhija5/hinglishNorm piyushmakhija5_hinglishNorm
git clone https://github.com/google-research-datasets/Hinglish-TOP-Dataset google-research-datasets_Hinglish-TOP-Dataset
git clone https://github.com/skmanish/hinglish-conv-dataset skmanish_hinglish-conv-dataset
cd .. && python scripts/prep_human.py      # writes data/data_human.json
```

To regenerate the AI text instead of using the included files, download the GGUF models with `data/scripts/pull.sh` and run `data/scripts/rungen.sh` (llama-cpp-python, CPU, about 1 hour per model).

Then train and evaluate:

```bash
pip install -r requirements-train.txt
python train.py && python finetune.py && python zeroshot.py && python merge_results.py && python make_examples.py
```

## 9. Limitations
- The model covers short, casual Hinglish only. It is not built for long essays, pure English or Devanagari script.
- The AI text comes from small open models. Newer or larger models may write differently.
- A detector score is evidence, not proof. Never use it alone to accuse anyone.

## 10. Roadmap

- [ ] Test against larger and newer AI models
- [ ] Lower the 9.5% of human texts that are wrongly flagged
- [ ] Cover longer text

## 11. Interview cheat sheet

**Why not just fine-tune a transformer?** I compared it. MuRIL reached 83.7 macro-F1 and HingBERT 90.0, against 91.0 for this much smaller model, which also runs in a browser.

**How do you know it is not using text length?** The human and AI sets have matching lengths: 13.8 and 14.1 words on average.

**How does it resist disguised text?** Short forms, typos and missing punctuation are added to the training data.

**How do you know the browser version is right?** A test compares its scores with Python on 798 texts.

## 12. References

1. Das, A. and Gambäck, B. (2014). Identifying Languages at the Word Level in Code-Mixed Indian Social Media Text. *ICON 2014*.
2. Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. and Lei, L. (2021). Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. *arXiv:2110.01052*.
3. Patwa, P. et al. (2020). SemEval-2020 Task 9: Sentiment Analysis for Code-Mixed Social Media Text. *SemEval 2020*. Source of the tweets and word-level language tags.
4. Hans, A. et al. (2024). Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text. *ICML 2024*. One of the baselines.
