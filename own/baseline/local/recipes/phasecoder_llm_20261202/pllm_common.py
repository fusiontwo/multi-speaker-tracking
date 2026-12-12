"""PLLM (PhaseCoder spatial-audio LLM, SUBSTITUTE LLM system): shared constants, label grids, answer formats, region rules.

SUBSTITUTE LLM, not PhaseCoder's Gemma system. Everything here follows arXiv v2 Sec. 3.3 / 4.2 / Appendix B-D where the paper
specifies it; the remaining choices are ours and are listed in PROTOCOL.md (Registered 2026-12-02 ... PLLM).
"""
import json
import math
import re
from pathlib import Path

OUT = Path('/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202')
ART = Path('/home/yereum/proj/multi-speaker/own/baseline/.artifacts')
LIBRI = ART / 'data/librispeech-spatex-train/LibriSpeech'
PC_DIR = OUT / 'data/librispeech-pc-dl'
PROMPTS = json.loads((OUT / 'data/prompts-appendixD.json').read_text())['tasks']

FS = 16000
WIN = 4000            # 250 ms PhaseCoder input window (33 STFT frames under the release STFT)
HOP = 2560            # 160 ms hop of the spatial tokens (Sec. 3.3)
N_SPATIAL = 188       # tokens per 30 s (Sec. 3.3: Gemma 3n pads to 30 s -> 188 tokens)
MAX_SCENE = 30 * FS

AZ_VALUES = [10 * i for i in range(36)]                     # Appendix D AZ list "000".."350"
EL_VALUES = [10 * i for i in range(19)]                     # Appendix D ELEV list "000".."180" (polar angle; 090 = horizontal)
DIST_DM = ['01', '06', '12', '17', '22', '28', '33', '39', '44', '49', '55', '60']   # Appendix D (decimeters)
DIST_GRID_M = [0.1 + j * (6.0 - 0.1) / 11 for j in range(12)]                       # Appendix B grid; rounds to DIST_DM

TASK_NAMES = {'T1': 'Source Localization', 'T2': 'Spatial Reasoning', 'T3': 'Spatial Transcription',
              'T4': 'Targeted Transcription'}


def snap_az(az):
    return (int(round(az / 10.0)) % 36) * 10


def snap_el(polar):
    return int(min(18, max(0, round(polar / 10.0)))) * 10


def snap_dist_dm(d):
    j = min(range(12), key=lambda i: abs(DIST_GRID_M[i] - d))
    return DIST_DM[j]


def circ_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


# Region rules, Appendix D Task 4 context: azimuth counter-clockwise, 0 = right, 90 = front, 180 = left, 270 = behind.
def is_left(az):
    return 90.0 < az % 360 < 270.0


def is_right(az):
    a = az % 360
    return a < 90.0 or a > 270.0


def is_front(az):
    return 0.0 < az % 360 < 180.0


def is_back(az):
    return 180.0 < az % 360 < 360.0


def leftness(az):
    return -math.cos(math.radians(az))       # larger = more to the left (az 180 is fully left)


def loc_fields(i, src):
    if src is None:
        return f'azimuth_degrees_{i}=none, elevation_degrees_{i}=none, distance_meters_{i}=none'
    return (f'azimuth_degrees_{i}={snap_az(src["az"]):03d}, elevation_degrees_{i}={snap_el(src["polar"]):03d}, '
            f'distance_meters_{i}={snap_dist_dm(src["dist"])}')


def answer_t1(present):
    """present: list (chronological) of source dicts actually audible (0-2)."""
    s = present + [None] * (2 - len(present))
    return f'{loc_fields(1, s[0])}, {loc_fields(2, s[1])}'


def answer_t3(present):
    s = present + [None] * (2 - len(present))
    parts = []
    for i, src in enumerate(s, 1):
        tr = 'none' if src is None else f'[{src["text"]}]'
        parts.append(f'transcript_{i}={tr}, {loc_fields(i, src)}')
    return ', '.join(parts)


def location_matches(sources, azimuth, distance_dm):
    """Return the audible speakers identified by a printed T4 location."""
    return [i for i, src in enumerate(sources) if not src['dropped']
            and snap_az(src['az']) == azimuth and snap_dist_dm(src['dist']) == distance_dm]


def unique_training_question(scene, question):
    """Preserve the native T4 answer when an archived location names two speakers."""
    if question['task'] != 'T4' or question['category'] != 'Specific location' or question['target_source'] is None:
        return question
    sources = scene['sources']
    target = question['target_source']
    src = sources[target]
    matches = location_matches(sources, snap_az(src['az']), snap_dist_dm(src['dist']))
    if matches == [target]:
        return question
    if len(matches) != 2 or target not in matches or answer_t4(src) != question['answer']:
        raise ValueError(f"Invalid T4 target in {scene['id']}")
    other = sources[next(i for i in matches if i != target)]
    if src['dist'] != other['dist']:
        category = 'Distance comparison closer' if src['dist'] < other['dist'] else 'Distance comparison further'
    elif leftness(src['az']) != leftness(other['az']):
        category = 'Azimuth comparison left' if leftness(src['az']) > leftness(other['az']) else 'Azimuth comparison right'
    else:
        raise ValueError(f"No unique relative T4 target in {scene['id']}")
    return dict(question, category=category, user=PROMPTS['T4']['user'][category][0])


def answer_t4(target):
    return 'none' if target is None else f'[{target["text"]}]'


# ------------------------------------------------------------------------------------------------- parsing (scorer A)
FIELD_RE = re.compile(r'(transcript|azimuth_degrees|elevation_degrees|distance_meters|distance_decimeters)_([12])\s*=\s*'
                      r'(\[[^\]]*\]?|none|-?\d+(?:\.\d+)?)', re.I)


def parse_fields(text):
    out = {}
    for name, idx, val in FIELD_RE.findall(text or ''):
        key = ('distance_meters' if name.lower().startswith('distance') else name.lower(), int(idx))
        if key in out:
            continue
        v = val.strip()
        if v.lower() == 'none':
            out[key] = None
        elif v.startswith('['):
            out[key] = v.strip('[]').strip()
        else:
            out[key] = float(v)
    return out


def norm_text(t):
    """WER normalisation (ours, registered): lower case, hyphens/dashes -> space, drop every character that is not a letter,
    digit, apostrophe or space, strip apostrophes at word edges, collapse whitespace."""
    t = (t or '').lower().replace('’', "'").replace('-', ' ').replace('—', ' ').replace('–', ' ')
    t = re.sub(r"[^a-z0-9' ]+", ' ', t)
    words = [w.strip("'") for w in t.split()]
    return ' '.join(w for w in words if w)
