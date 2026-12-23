# HinglishGuard: detecting AI-written Hinglish

HinglishGuard is a sentence-level detector for **Hinglish**: Hindi written in English (Roman) letters, mixed with English, the way people in India text and tweet. It labels each sentence as **AI**, **Human** or **Uncertain**, and explains its decision word by word.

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

## Project layout
| Path | What it is |
|---|---|
| `detector/text.py` | cleaning, tokenising, sentence splitting |
| `detector/codemix.py` | Hindi/English word tagger, CMI and style features |
| `detector/model.py` | n-gram model, fusion, Learn-then-Test threshold, `analyze()` |
| `detector/attacks.py` | humaniser, normalisation and typo edits |
| `train.py` | builds the dataset, trains every model, evaluates, saves `models/` |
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

Then train and evaluate:

```bash
pip install -r requirements-train.txt
python train.py && python finetune.py && python zeroshot.py && python merge_results.py && python make_examples.py
```

## Limitations
- The model covers short, casual Hinglish only. It is not built for long essays, pure English or Devanagari script.
- The AI text comes from small open models. Newer or larger models may write differently.
- A detector score is evidence, not proof. Never use it alone to accuse anyone.
