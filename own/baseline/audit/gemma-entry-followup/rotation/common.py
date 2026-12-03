import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
RECIPE = BASE/'recipes/phasecoder_llm_20261202'
sys.path.insert(0,str(RECIPE))
import pllm_common as C
import pllm_gemma_run as run
import pllm_gemma_rotation as rot

ROOT = C.OUT
DATA = ROOT/'data'
OUT = ROOT/rot.FOLDER


def write(path, obj):
    run.install(path, (json.dumps(obj, indent=1)+'\n').encode())


def rosters(split):
    return run.read_scenes(DATA/f'specs-{split}.jsonl')


def hash_obj(obj):
    return hashlib.sha256(run.encoded(obj)).hexdigest()
