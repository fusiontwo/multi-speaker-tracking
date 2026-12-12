#!/bin/bash
# Download ibm-granite/granite-speech-3.3-2b at pinned revision 4ac2f02f (Apache-2.0, ungated) into one folder; no HF cache.
set -u
REV=4ac2f02f413c6169ae8c0ccc217115a366e552d7
D=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202/model/granite-speech-3.3-2b@4ac2f02f
cd "$D" || exit 1
export HTTPS_PROXY=http://127.0.0.1:8899
TOK=$(cat ~/.cache/huggingface/token)
for f in README.md config.json generation_config.json model.safetensors.index.json adapter_config.json added_tokens.json chat_template.jinja merges.txt preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json adapter_model.safetensors model-00004-of-00004.safetensors model-00001-of-00004.safetensors model-00002-of-00004.safetensors model-00003-of-00004.safetensors; do
  if [ -s "$f" ] && [ -f "$f.done" ]; then echo "skip $f"; continue; fi
  for attempt in 1 2 3 4 5; do
    curl -sSL --fail -C - -H "Authorization: Bearer $TOK" "https://huggingface.co/ibm-granite/granite-speech-3.3-2b/resolve/$REV/$f" -o "$f" && { touch "$f.done"; echo "$(date -Iseconds) ok $f $(stat -c %s $f)"; break; }
    echo "$(date -Iseconds) retry $f attempt $attempt"; sleep 5
  done
done
sha256sum *.safetensors > sha256.txt
echo "$(date -Iseconds) DOWNLOAD_END"
