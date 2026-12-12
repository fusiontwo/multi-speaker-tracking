#!/bin/bash
set -eu
a=$(realpath .artifacts)
m="$a/outputs/dixtral-asr-torch210-nsf-primary/public-model-copy"
# Keep the original recipe and absolute model argument. Only this job sees the verified public copy.
exec bwrap --die-with-parent --bind / / --dev-bind /dev /dev --proc /proc --ro-bind "$m" "$a/models/dixtral" \
  --chdir "$PWD" /bin/bash audit/completion-20261203/dixtral/dispatch.sh
