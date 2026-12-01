import json, sys, os
from pathlib import Path
import soundfile as sf
O = Path('/home/yereum/speech-official-XyMSS1/outputs')
res = {}
for run in sys.argv[1:]:
    rows = [json.loads(l) for l in (O/run/'audio.jsonl').read_text().splitlines()]
    bad = []
    info_set = set()
    for r in rows:
        p = Path(r['audio_filepath'])
        real = p.resolve()
        i = sf.info(str(real))
        info_set.add((i.samplerate, i.channels, i.subtype, i.format))
        exp = round(r['duration'] * 16000)
        if i.frames != exp or abs(r['duration']*16000 - exp) > 1e-6 or r['offset'] != 0:
            bad.append((p.stem, i.frames, r['duration']))
        # reference extent
        ends = [float(l.split()[3]) + float(l.split()[4]) for l in open(r['rttm_filepath']) if l.strip()]
        starts = [float(l.split()[3]) for l in open(r['rttm_filepath']) if l.strip()]
        if max(ends) > r['duration'] + 1e-9 or min(starts) < 0:
            bad.append((p.stem, 'ref_extent', min(starts), max(ends), r['duration']))
    res[run] = dict(n=len(rows), formats=sorted(map(str, info_set)), problems=bad,
                    sources=sorted({str(Path(r['audio_filepath']).resolve().parent) for r in rows}))
    print(run, len(rows), sorted(map(str, info_set)), 'problems:', bad, res[run]['sources'])
json.dump(res, open('audio_frames_check.json', 'w'), indent=1)
