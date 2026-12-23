#!/bin/sh
cd /home/user/hg
for m in llama3.2-3b-q4km.gguf qwen2.5-3b-q4km.gguf gemma3-4b-q4km.gguf; do
  python3 generate.py $m '{"tweet":400,"chat":240,"command":160}'
done
echo ALLDONE
