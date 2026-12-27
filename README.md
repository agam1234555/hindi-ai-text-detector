# HinglishGuard

[![Test and deploy](https://github.com/agam1234555/hindi-ai-text-detector/actions/workflows/pages.yml/badge.svg)](https://github.com/agam1234555/hindi-ai-text-detector/actions/workflows/pages.yml)

Finds AI-written text in the three ways people in India write online:

- **Hinglish**: Hindi typed in English letters and mixed with English (*"yaar kal ka plan cancel ho gaya"*)
- **Hindi** in Devanagari (*"कल का प्लान रद्द हो गया"*)
- **English**

It detects the language, uses the detector trained for it, labels each sentence **AI**, **Human** or **Uncertain**, and shows which words gave it away.

**[Open the live demo](https://agam1234555.github.io/hindi-ai-text-detector/)**. It runs fully in your browser, so your text is not sent anywhere.

**[Open the live server version](https://hinglishguard-y336.onrender.com)**. This one sends your text to the FastAPI server to be scored; the server does not store it. It runs on a free plan, so the first visit can take about a minute while it wakes up.

![HinglishGuard checking a message, sentence by sentence](assets/detect.png)

**Stack:** Python 3.13, scikit-learn, FastAPI, plain JavaScript, pytest, Docker, GitHub Actions, live demo on GitHub Pages. MuRIL, HingBERT and RoBERTa as baselines. 23 tests.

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

Most AI-text detectors are built for clean English. Hinglish has no fixed spelling (*nahi*, *nhi*, *nai*), switches language mid-sentence, and is easy to disguise with chat short forms. I built a matched dataset for it and tested what survives those edits. The same method then gave a Hindi and an English detector, so one app covers all three.

## 2. What it does

- **Detect the language.** Picks the Hinglish, Hindi or English detector for each text. You can also choose it yourself.
- **Detect AI text.** Scores every sentence, tags each word as Hindi or English, and highlights the words behind the score.
- **Attack lab.** Edits AI text the way people try to hide it, then compares the detector with a simple word-based one.
- **Batch check.** Up to 500 texts from a `.txt` or `.csv` file, in any mix of the three languages.
- **Results.** Every number below, with charts.

| Word influence | Attack lab |
|---|---|
| ![Words coloured by how far they pushed the score](assets/words.png) | ![AI text rewritten with chat short forms and scored again](assets/attack.png) |

## 3. Results

All numbers are on held-out test sets the models never saw. Macro-F1 and AUROC run from 0 to 100, higher is better.

| Language | Test set | Macro-F1 | AUROC | Best other model (macro-F1) |
|---|---|---:|---:|---|
| Hinglish | 589 texts: 3 open LLMs vs real tweets, chats and requests | **91.0** | 97.3 | Character n-grams 91.0, HingBERT 90.0 |
| Hindi | 1,500 passages from IndicDetect: GPT-4.1, DeepSeek-V3, Qwen-Plus vs human | 94.5 | 98.8 | **MuRIL 96.6** |
| English | 356 texts: 3 open LLMs vs real tweets, chats and requests | 85.1 | 93.3 | **RoBERTa 87.1** |

**Language router:** 98.2% of 4,000 texts go to the right detector.

- **On clean text it does not win everywhere.** Fine-tuned MuRIL is better on Hindi, fine-tuned RoBERTa is better on English, and on Hinglish it ties with character n-grams.
- **Its strength is text that has been edited to hide AI.** Macro-F1 when only the AI texts are edited:

| Edit | HinglishGuard | Fine-tuned transformer | Word n-grams |
|---|---:|---:|---:|
| Hinglish, chat short forms | **87.8** | 80.2 (HingBERT) | 71.1 |
| Hindi, misspellings | **86.0** | 62.4 (MuRIL) | 84.1 |
| Hindi, alternative spellings | **92.5** | 78.5 (MuRIL) | 86.9 |
| Hindi, paraphrase | 90.1 | **95.3** (MuRIL) | 83.6 |
| English, chat short forms | **82.2** | 71.7 (RoBERTa) | 75.9 |

- **It is not best on every edit.** MuRIL wins on Hindi paraphrase, and plain word n-grams win on Hinglish with case and punctuation removed (88.6 against 86.9).
- **It wrongly flags human texts:** 9.5% in Hinglish, 5.6% in Hindi, 9.6% in English. That is too high to accuse anyone on.
- **New AI models are harder.** With one AI model held out of training, macro-F1 falls to between 74 and 89 for Hinglish, 90 and 91 for Hindi, and 70 and 75 for English.
- **The English model does not transfer to long answers.** On ChatGPT answers from HC3 every trained model is close to chance (AUROC 53 here, 57 for RoBERTa).
- **Saying "Uncertain" works.** At the strictest setting the Hinglish model labels 61% of texts and gets 0.8% of those wrong; the Hindi model labels 95% and gets 3.8% wrong. The English model cannot promise 5% errors, so at that setting it answers "Uncertain" every time.

All figures are in [`models/metrics.json`](models/metrics.json) (Hinglish), [`models/hi/metrics.json`](models/hi/metrics.json), [`models/en/metrics.json`](models/en/metrics.json) and [`models/router.json`](models/router.json).

## 4. How it works

```mermaid
flowchart LR
  T[Text] --> Q[Language router<br/>Hinglish, Hindi or English] --> C[Clean and split<br/>into sentences]
  C --> N[Character and word<br/>n-grams]
  C --> L[Hindi / English<br/>word tagger]
  L --> S[16 style features<br/>code-mixing, short forms,<br/>punctuation]
  N --> F[Fusion<br/>logistic regression]
  S --> F
  F --> R[Risk control] --> O[AI / Human / Uncertain]
```

Each language has its own detector with this same design.

1. **Language router.** Mostly Devanagari letters means Hindi. Otherwise, at least 30% Hindi words means Hinglish, and anything else is English.
2. **Matched data.** For Hinglish, 1,949 human texts from three public corpora, and 1,949 from Llama 3.2 3B, Qwen 2.5 3B and Gemma 3 4B. The AI texts were prompted with real examples of the same type and topic, and lengths match (13.8 and 14.1 words), so length cannot give the answer away. English uses the same three models and method with 1,174 texts of each kind. Hindi uses the IndicDetect benchmark, with 3,149 passages of each kind.
3. **Code-mixing features.** The word tagger gives the Code-Mixing Index [1] and the rate of language switches. Short forms, dropped vowels and punctuation habits make up the rest.
4. **Training on edited copies.** The model sees short forms (not for Hindi, which has none in Devanagari), missing punctuation and typos during training.
5. **Honest abstention.** Learn-then-Test [2] picks the confidence needed to keep errors under the chosen limit.

### The browser demo

`web/build.py` exports the three trained models, and `web/detector.js` repeats the Python maths in JavaScript, including the language router. A visitor downloads the shared word tagger (about 1.4 MB) and then only the detectors they use (1.1 to 2.3 MB each), roughly half that when compressed. Tests run both versions on more than 1,100 texts and fail if any score differs by more than 0.00001.

### Batch speed

A file is scored as one matrix per language, on a worker thread. Measured with 500 Hinglish texts, median of five runs on a 4-core Linux machine:

| | Before | Now |
|---|---|---|
| Time for the file | 3.92 s | 0.16 s |
| Slowest health check meanwhile | 3.87 s | 0.05 s |

Health checks waited because the old version ran on the event loop. The verdicts and scores were identical.

## 5. Run locally

Python 3.13. No keys or accounts.

```bash
git clone https://github.com/agam1234555/hindi-ai-text-detector.git
cd hindi-ai-text-detector
pip install -r requirements.txt
uvicorn app.main:app --reload      # http://localhost:8000
```

Or with Docker:

```bash
docker build -t hinglishguard .
docker run -p 8000:8000 hinglishguard      # http://localhost:8000
```

To build the browser version instead: `python web/build.py`, then serve `dist-web/` with any static server.

## 6. Project layout

| Path | What it is |
|---|---|
| `detector/text.py` | cleaning, tokenising, sentence splitting |
| `detector/codemix.py` | Hindi/English word tagger and style features |
| `detector/model.py` | n-gram model, fusion, risk control, `analyze()` |
| `detector/attacks.py` | the three evasion edits |
| `detector/router.py` | picks Hinglish, Hindi or English for a text |
| `app/` | FastAPI backend and the web UI |
| `web/` | browser version: model export, JavaScript detector, API stand-in |
| `models/`, `models/hi/`, `models/en/` | the Hinglish, Hindi and English models with their results |
| `train.py --lang hinglish/hi/en`, `finetune.py`, `zeroshot.py` | the model, the transformer baselines, the zero-shot baselines |
| `router_eval.py` | measures the language router |
| `merge_results.py`, `make_examples.py` | combine the results, write the demo examples |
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

**Hindi** uses the IndicDetect benchmark: human text against GPT-4.1, DeepSeek-V3 and Qwen-Plus, plus misspelling, alternative-spelling, synonym and paraphrase attacks. Clone https://github.com/NLP2CT/IndicDetect to `data/raw/IndicDetect` (see that repo for the data licence).

**English** human text comes from TweetEval tweets, DailyDialog chats and the English side of Hinglish-TOP. Put the TweetEval file at `data/en/raw/sentiment/train-00000-of-00001.parquet` (Hugging Face `cardiffnlp/tweet_eval`) and unzip DailyDialog's `train.zip` (Hugging Face `roskoN/dailydialog`) to `data/en/raw/dd/`. Then run `python data/en/prep_english.py data/raw/google-research-datasets_Hinglish-TOP-Dataset`, which writes `data/en/data_human_en.json`. The AI text is included in `data/en/gen_en_*.jsonl`, made with `data/en/generate_en.py`. ChatGPT answers from HC3 (`open_qa.jsonl` and `reddit_eli5.jsonl` in `data/en/raw/`) are the unseen-model test.

Then train and evaluate:

```bash
pip install -r requirements-train.txt
python train.py --lang hinglish && python finetune.py && python zeroshot.py && python merge_results.py
python train.py --lang hi --indicdetect data/raw/IndicDetect
python train.py --lang en
python make_examples.py && python router_eval.py data data/raw/IndicDetect
```

The baselines for Hindi and English use the same scripts: `finetune.py` and `zeroshot.py` take `--lang hi` or `--lang en`, and `merge_results.py` takes `hi` or `en`.

## 9. Limitations
- The Hinglish and English models cover short, casual text (tweets, chats, requests). The Hindi model covers passages of 25 to 60 words of news, reviews, academic and creative writing.
- The router can pick the wrong language for very short texts, or for English with one or two Hindi words. On noisy social-media Hinglish it sends about a quarter of texts to the English detector. You can always choose the language yourself.
- The Hinglish and English AI text comes from small open models. Newer or larger models may write differently.
- A detector score is evidence, not proof. Never use it alone to accuse anyone.

## 10. Roadmap

- [ ] Test against larger and newer AI models
- [ ] Lower the share of human texts that are wrongly flagged (9.5% in Hinglish)
- [ ] Cover longer text

## 11. Interview cheat sheet

**Why not just fine-tune a transformer?** I compared it. MuRIL reached 83.7 macro-F1 and HingBERT 90.0, against 91.0 for this much smaller model, which also runs in a browser. For clean Hindi and English the transformers do win (96.6 against 94.5, and 87.1 against 85.1), but they lose much more when the text is edited.

**How do you know it is not using text length?** The human and AI sets have matching lengths: 13.8 and 14.1 words on average in Hinglish, 34.8 and 34.9 in Hindi, 13.3 and 13.4 in English.

**How does it resist disguised text?** Short forms, typos and missing punctuation are added to the training data.

**How do you know the browser version is right?** Tests compare its scores with Python on more than 1,100 texts across the three languages.

**Why three models and not one?** Each language has its own human sources and its own giveaways. Separate models can be tested, tuned and explained one at a time.

## 12. References

1. Das, A. and Gambäck, B. (2014). Identifying Languages at the Word Level in Code-Mixed Indian Social Media Text. *ICON 2014*.
2. Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. and Lei, L. (2021). Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. *arXiv:2110.01052*.
3. Patwa, P. et al. (2020). SemEval-2020 Task 9: Sentiment Analysis for Code-Mixed Social Media Text. *SemEval 2020*. Source of the tweets and word-level language tags.
4. Hans, A. et al. (2024). Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text. *ICML 2024*. One of the baselines.
5. IndicDetect (NLP2CT). Hindi human and AI text with adversarial test sets. https://github.com/NLP2CT/IndicDetect
6. Guo, B. et al. (2023). How Close is ChatGPT to Human Experts? *arXiv:2301.07597*. Source of the HC3 answers.
7. Barbieri, F. et al. (2020). TweetEval. *Findings of EMNLP 2020*. Li, Y. et al. (2017). DailyDialog. *IJCNLP 2017*. Sources of the English human text.
