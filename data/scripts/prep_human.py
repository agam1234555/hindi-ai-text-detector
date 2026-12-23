import csv, ast, json, re, random
from pathlib import Path
R = Path(__file__).resolve().parent.parent / 'raw'
def clean(t):
    t = re.sub(r'https?\s*/\s*/\s*t\s*\.\s*co\s*/\s*\S+', ' ', t)
    t = re.sub(r'https?://\S+', ' ', t)
    t = re.sub(r'@\s*_?\s*\w+(\s*_\s*\w+)*', ' ', t)
    t = re.sub(r':[A-Za-z0-9_\-]+:', ' ', t)
    t = re.sub(r'\bRT\b', ' ', t)
    t = re.sub(r"\s*([’'])\s*", r'\1', t)
    t = t.replace('…', ' ').replace('#', ' ')
    t = re.sub(r'\s+([.,!?;:)])', r'\1', t)
    t = re.sub(r'\(\s+', '(', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t
out = []
rows = list(csv.reader(open(R/'Mohitasudani_Sentimix-hinglish/Data_train/Preprocessing/tweets.csv', encoding='utf-8')))
for r in rows:
    try: toks = [ast.literal_eval(c) for c in r[1:] if c.strip()]
    except Exception: continue
    langs = [l for _, l in toks]
    t = clean(" ".join(w for w, _ in toks))
    if len(t.split()) >= 6 and langs.count('Hin') >= 2:
        out.append({"text": t, "label": 0, "source": "sentimix_tweet", "style": "tweet"})
d = json.load(open(R/'piyushmakhija5_hinglishNorm/dataset/hinglishNorm.json'))
for x in d:
    t = clean(x['inputText'])
    if len(t.split()) >= 4:
        out.append({"text": t, "label": 0, "source": "hinglishnorm_chat", "style": "chat"})
for split in ['train', 'validation', 'test']:
    for r in csv.DictReader(open(R/f'google-research-datasets_Hinglish-TOP-Dataset/Dataset/Human Annotated Data/{split}.tsv', encoding='utf-8'), delimiter='\t'):
        t = clean(r['cs_query'])
        if len(t.split()) >= 4:
            out.append({"text": t, "label": 0, "source": "hinglishtop_command", "style": "command"})
seen = set(); ded = []
for x in out:
    k = x['text'].lower()
    if k not in seen: seen.add(k); ded.append(x)
random.Random(0).shuffle(ded)
from collections import Counter
print(len(ded), Counter(x['source'] for x in ded))
json.dump(ded, open(Path(__file__).resolve().parent.parent / 'data_human.json', 'w'), ensure_ascii=False)
for s in ['tweet','chat','command']:
    print(s, [x['text'] for x in ded if x['style']==s][:3])
