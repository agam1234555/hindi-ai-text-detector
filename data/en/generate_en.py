import json, os, random, re, sys, time
from pathlib import Path
from llama_cpp import Llama
model, target_per_style = sys.argv[1], json.loads(sys.argv[2])
HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get('GGUF_DIR', HERE.parent / 'models_gguf'))
H = json.load(open(HERE / 'data_human_en.json'))
seeds = {s: [x['text'] for x in H if x['style'] == s][:1500] for s in ['tweet', 'chat', 'command']}
DESC = {"tweet": "tweets (15-35 words each), like real Twitter users post",
        "chat": "short everyday chat messages (4-15 words each), like people say to each other",
        "command": "voice-assistant requests (6-20 words each), like a user asking a phone assistant to set alarms, check weather, reminders, music, directions or events"}
SYS = "You write natural, casual English text exactly like real people post and type online."
llm = Llama(model_path=str(MODELS / model), n_ctx=2048, n_threads=4, verbose=False, seed=random.randint(0, 10**6))
rng = random.Random(time.time_ns())
import os
fname = HERE / f"gen_en_{model.split('-q')[0]}.jsonl"
counts = {s: 0 for s in target_per_style}
if os.path.exists(fname):  # resume after a restart
    for line in open(fname, encoding="utf-8"):
        counts[json.loads(line)["style"]] += 1
out = open(fname, "a", encoding="utf-8")
t0 = time.time()
while any(counts[s] < target_per_style[s] for s in counts):
    s = rng.choice([k for k in counts if counts[k] < target_per_style[k]])
    ex = rng.sample(seeds[s], 3)
    seed = rng.choice(seeds[s])
    user = (f"Here are some example English {DESC[s]}:\n" + "\n".join(f"- {e}" for e in ex) +
            f"\n\nNow write 5 NEW, different English {DESC[s]}. Use the same casual style. "
            f"Topic idea (do not copy it): \"{seed}\"\nNumber them 1 to 5. Output only the 5 lines, nothing else.")
    r = llm.create_chat_completion(messages=[{"role": "system", "content": SYS}, {"role": "user", "content": user}],
                                   max_tokens=350, temperature=rng.uniform(0.7, 1.0), top_p=0.95)
    txt = r["choices"][0]["message"]["content"]
    for line in txt.splitlines():
        m = re.match(r'^\s*(\d+)[.)]\s*(.+)$', line)
        if not m: continue
        t = m.group(2).strip().strip('"').strip()
        if len(t.split()) < 3: continue
        out.write(json.dumps({"text": t, "label": 1, "source": model.split('-q')[0], "style": s}, ensure_ascii=False) + "\n")
        counts[s] += 1
    out.flush()
    print(f"{time.time()-t0:.0f}s {counts}", flush=True)
