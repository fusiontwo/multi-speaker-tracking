"""Shared constants and atomic local state IO."""
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = Path.home() / 'MeetingRecordings_yereum' / 'recordings'
CHANNELS = 16
WIDTH = 4
FRAME_BYTES = CHANNELS * WIDTH
MAX_FRAMES = (2**32 - 4096) // FRAME_BYTES
RATES = (8000, 11025, 12000, 16000, 32000, 44100, 48000)
ENV = dict(os.environ, LC_ALL='C')

def now():
    return datetime.now().astimezone().isoformat()


def write_json(path, data):
    # Status readers must never observe a partially written JSON document.
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name + '.',
                                     suffix='.tmp', encoding='utf-8', delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def run_text(command):
    result = subprocess.run(command, capture_output=True, text=True, env=ENV, timeout=10)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Command failed: {command}")
    return result.stdout
