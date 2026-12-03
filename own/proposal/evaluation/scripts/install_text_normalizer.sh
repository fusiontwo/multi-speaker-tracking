#!/usr/bin/env bash
# Install the CHiME-8 English text normalizer in the scoring venv.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=152882404f572d40769ef02bf91c5a9a9cfc9c78
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
curl -fsSL --retry 3 "https://codeload.github.com/chimechallenge/chime-utils/tar.gz/$revision" -o "$archive"
echo "f4fcd6f9f4e1802ab965d5ab7e846e543800204c3361d8028c414b1088677880  $archive" | sha256sum -c -
target=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
tar -xzf "$archive" --strip-components=3 -C "$target" "chime-utils-$revision/chime_utils/text_norm/whisper_like"
