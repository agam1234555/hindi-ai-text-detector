#!/bin/sh
# Generates the English AI texts. Put the GGUF files in data/models_gguf/ (see data/scripts/pull.sh) or set GGUF_DIR.
cd "$(dirname "$0")"
for m in llama3.2-3b-q4km.gguf qwen2.5-3b-q4km.gguf gemma3-4b-q4km.gguf; do
  python3 generate_en.py $m '{"tweet":200,"chat":120,"command":80}'
done
echo ALLDONE
