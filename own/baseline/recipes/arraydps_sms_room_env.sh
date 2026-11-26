#!/usr/bin/env bash
# Prepare the data publisher's RIR generator using the verified numerical runtime.
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
r=$(realpath "$base/.artifacts")
checkout() {
    local name=$1 url=$2 revision=$3
    local directory="$r/src/$name"
    if [[ ! -d "$directory" ]]; then
        git clone "$url" "$directory"
        git -C "$directory" checkout --detach "$revision"
    fi
    test "$(git -C "$directory" rev-parse HEAD)" = "$revision"
    git -C "$directory" diff --quiet "$revision"
}
checkout sms-wsj https://github.com/fgnt/sms_wsj.git f6b94bb987d620fc8bbe005a92bd042e09a68d9b
checkout sms-wsj-rirgen https://github.com/boeddeker/rirgen.git bdcfa3d4079454e4518a94e03a6a22f29bc56b6d
numeric="$r/env/spatex/bin/python"
target="$r/env/sms-wsj-rooms"
if [[ ! -x "$target/bin/python" ]]; then
    "$numeric" -m venv "$target"
fi
py="$target/bin/python"
site=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$numeric" -c 'import sysconfig; print(sysconfig.get_path("purelib"))' > "$site/speech-numeric-base.pth"
"$py" -c 'import numpy, scipy, soundfile, Cython; assert (numpy.__version__,scipy.__version__,soundfile.__version__,Cython.__version__) == ("1.23.5","1.10.1","0.13.1","3.2.9")'
"$py" -m pip install --no-cache-dir -r "$base/locks/sms-wsj-room-python38.txt"
if ! "$py" -c 'from rirgen import generate_rir' 2>/dev/null; then
    "$py" -m pip install --no-cache-dir --no-build-isolation --no-deps "$r/src/sms-wsj-rirgen"
fi
archive_py=python3.13
archive_site="$r/env/sms-wsj-archive-py313"
if ! PYTHONPATH="$archive_site" "$archive_py" -c 'import indexed_gzip; assert indexed_gzip.__version__=="1.10.3"' 2>/dev/null; then
    "$archive_py" -m pip install --no-cache-dir --no-deps --target "$archive_site" indexed_gzip==1.10.3
fi
