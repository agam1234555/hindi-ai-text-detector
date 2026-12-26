# HinglishGuard: detecting AI-written Hinglish, Hindi and English

HinglishGuard is a sentence-level AI-text detector for the three ways people in India write online:
- **Hinglish**: Hindi in English (Roman) letters, mixed with English (*"yaar kal ka plan cancel ho gaya"*);
- **Hindi** in Devanagari (*"कल का प्लान रद्द हो गया"*);
- **English**.

It first detects the language of the text, then sends it to a detector trained for that language. Each sentence is labelled **AI**, **Human** or **Uncertain**, and the decision is explained word by word.

## Results (held-out test sets)
| Language | Test data | Macro-F1 | AUROC | Best baseline |
|---|---|---|---|---|
| Hinglish | 589 texts, 3 open LLMs vs SentiMix / hinglishNorm / Hinglish-TOP | 91.0 | 97.3 | char n-gram 91.0, HingBERT 90.0 |
| Hindi | 1,500 passages, IndicDetect (GPT-4.1, DeepSeek-V3, Qwen-Plus) | 94.5 | 98.8 | MuRIL fine-tuned 96.6 (but 62.4 under misspelling) |
| English | 356 texts, 3 open LLMs vs TweetEval / DailyDialog / Hinglish-TOP English | 85.1 | 93.3 | RoBERTa fine-tuned 87.1 (but 71.7 under short forms) |
| Language router | 4,000 texts in the three languages | 98.2% correct | | |

On clean text a fine-tuned transformer wins for Hindi (MuRIL) and English (RoBERTa). HinglishGuard's strength is robustness to editing: chat short forms 87.8 for Hinglish (word baseline 71.1, HingBERT 80.2), misspelling 86.0 for Hindi (MuRIL 62.4, char n-gram 72.5) and short forms 82.2 for English (RoBERTa 71.7). It is not best on every edit: on Hindi LLM paraphrase MuRIL leads (95.3 vs 90.1), and on milder edits such as lower-casing it is within 2 points of the best model.

An honest negative result: on long ChatGPT answers from HC3, a different domain from the short casual English training data, every trained English model is close to chance (HinglishGuard AUROC 53).

## What is new
1. **Matched-prompt Hinglish corpus.**
   - Human text comes from three public corpora: SentiMix tweets, hinglishNorm chats and Google Hinglish-TOP assistant requests.
   - AI text comes from three open LLMs (Llama-3.2-3B, Qwen2.5-3B, Gemma-3-4B). Each LLM was prompted with real human examples of the same text type and topic.
   - Human texts are length-matched to the AI texts, so length cannot give the answer away.
   - GPT-4 Hinglish conversations are kept as a test set from a generator the model never saw.
2. **Code-mixing-aware features.**
   - A Hindi/English word tagger supplies the Code-Mixing Index (Das & Gambäck 2014) and the rate of language switches.
   - Chat short forms (nhi, kr, h), vowel-dropped words, punctuation habits and other style signals make up 16 features.
   - These features are fused with character and word n-grams.
3. **Hardened against evasion.** Training includes copies edited in three ways: humaniser short forms, removed punctuation and case, and typos.
4. **Honest abstention.** Learn-then-Test risk control (Angelopoulos et al. 2021) decides when to say *Uncertain*.
5. **Strong baselines.** The project compares against:
   - word and character n-grams;
   - fine-tuned MuRIL and HingBERT;
   - zero-shot log-likelihood and Binoculars.

6. **Three languages, one app.** A script-and-word language router (Devanagari share, then the share of Roman Hindi words) picks the Hinglish, Hindi or English detector. Each detector is trained the same way on its own data, and the app also lets you choose the language yourself.

## Project layout
| Path | What it is |
|---|---|
| `detector/text.py` | cleaning, tokenising, sentence splitting |
| `detector/codemix.py` | Hindi/English word tagger, CMI and style features |
| `detector/model.py` | n-gram model, fusion, Learn-then-Test threshold, `analyze()` |
| `detector/attacks.py` | humaniser, normalisation and typo edits |
| `detector/router.py` | picks Hinglish, Hindi or English for a text |
| `train.py --lang hinglish/hi/en` | builds the dataset, trains every model, evaluates, saves `models/` (Hinglish), `models/hi/` or `models/en/` |
| `router_eval.py` | measures the language router, saves `models/router.json` |
| `finetune.py` | MuRIL / HingBERT fine-tuning baselines |
| `zeroshot.py` | log-likelihood and Binoculars baselines |
| `merge_results.py` | adds the transformer and zero-shot results to `models/metrics.json` |
| `make_examples.py` | picks demo examples from the test split |
| `app/` | FastAPI backend and the web UI (HTML/CSS/JS) |

## Run locally
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://localhost:8000
```

## Reproduce training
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

**Hindi** uses the IndicDetect benchmark (Hindi human text vs GPT-4.1, DeepSeek-V3 and Qwen-Plus, plus misspelling, alternate-spelling, synonym and paraphrase attacks). Clone it to `data/raw/IndicDetect` from https://github.com/NLP2CT/IndicDetect (see that repo for the data licence).

**English** human text comes from TweetEval sentiment tweets, DailyDialog chats and the English side of Hinglish-TOP. Put the TweetEval file at `data/en/raw/sentiment/train-00000-of-00001.parquet` (Hugging Face `cardiffnlp/tweet_eval`) and unzip DailyDialog's `train.zip` (Hugging Face `roskoN/dailydialog`) to `data/en/raw/dd/`, then run `python data/en/prep_english.py data/raw/google-research-datasets_Hinglish-TOP-Dataset`, which writes `data/en/data_human_en.json`. The English AI text (`data/en/gen_en_*.jsonl`) was generated with the same three open LLMs and the same matched-prompt method (`data/en/generate_en.py`). HC3 ChatGPT answers are the unseen-generator test set.

Then train and evaluate:

```bash
pip install -r requirements-train.txt
python train.py --lang hinglish && python finetune.py && python zeroshot.py && python merge_results.py
python train.py --lang hi --indicdetect data/raw/IndicDetect
python train.py --lang en
python make_examples.py && python router_eval.py data data/raw/IndicDetect
```

## Limitations
- The Hinglish and English models cover short, casual text (tweets, chats, requests). The Hindi model covers 25 to 60 word passages of news, reviews, academic and creative writing.
- The language router can mislabel very short texts or English with only one or two Hindi words. You can always pick the language yourself.
- The AI text comes from small open models. Newer or larger models may write differently.
- A detector score is evidence, not proof. Never use it alone to accuse anyone.
