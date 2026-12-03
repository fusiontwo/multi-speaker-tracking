#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
curl -fsSL --retry 3 'https://raw.githubusercontent.com/microsoft/NOTSOFAR1-Challenge/6f58e08b008f7530ba4141f0aeb02447c70b6fd7/utils/mic_array_model.py' -o configs/official_array.py
echo "4289bd2651cd90a345a70bdd89329db25f0031d69b46c125920166ea00d110c5  configs/official_array.py" | sha256sum -c -
