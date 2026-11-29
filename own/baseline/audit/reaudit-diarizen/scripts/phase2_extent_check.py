"""Why a whole-recording UEM changes DER (scripts/phase2_uem_check.py): reference and system turns that end after the audio does.
Usage: <python with soundfile> -I phase2_extent_check.py <artifacts> <out.json>"""
import json, sys
from pathlib import Path
import soundfile as sf

root, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
for corpus in ('nsf', 'msdwild', 'voxconverse'):
    if corpus == 'voxconverse':
        rows = json.loads((root / 'data/voxconverse/manifest.json').read_text()); path = lambda r: root / 'data/voxconverse/audio' / (r['uid'] + '.flac')
        ref = root / 'outputs/diarizen-b32-voxconverse/reference.txt'
    else:
        rows = json.loads((root / 'data/diarization-benchmarks' / corpus / 'manifest.json').read_text()); path = lambda r: Path(r['file'])
        ref = root / {'nsf': 'data/diarizen-nsf-reference/rttm', 'msdwild': 'data/diarization-benchmarks/msdwild/rttm'}[corpus]
    rates = {sf.info(str(path(r))).samplerate for r in rows[:20]}
    frames_ok = all(sf.info(str(path(r))).frames == r['frames'] for r in rows[:20])
    dur = {r['uid']: r['frames'] / 16000 for r in rows}

    def beyond(lines):
        n = 0; sec = 0.0; recs = set()
        for l in lines:
            f = l.split()
            if not f or f[0] != 'SPEAKER':
                continue
            s, d, u = float(f[3]), float(f[4]), f[1]
            if s + d > dur[u] + 1e-6:
                n += 1; sec += s + d - max(s, dur[u]); recs.add(u)
        return dict(turns=n, seconds=round(sec, 3), recordings=len(recs))
    entry = dict(sample_rates_first20=sorted(rates), manifest_frames_equal_first20=frames_ok, reference_past_end=beyond(ref.read_text().splitlines()))
    for model in ('diarizen', 'diarizen-v2'):
        lines = [l for p in sorted((root / 'outputs' / f'{model}-b32-{corpus}').glob('*.rttm')) for l in p.read_text().splitlines()]
        entry[f'{model}_system_past_end'] = beyond(lines)
    res[corpus] = entry
    print(corpus, entry, flush=True)
out.write_text(json.dumps(res, indent=1))
