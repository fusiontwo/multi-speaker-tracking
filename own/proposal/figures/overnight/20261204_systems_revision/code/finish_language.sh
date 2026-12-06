#!/usr/bin/env bash
set -euo pipefail
scriptdir="$(cd "$(dirname "$0")" && pwd)"
while systemctl --user is-active --quiet proposal-systems-revision-language.service; do sleep 20; done
/usr/bin/python3 -Bu "$scriptdir/language.py"
/usr/bin/python3 -Bu "$scriptdir/language.py" --ami
