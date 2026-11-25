"""Test whether any one-to-one speaker mapping explains the legacy report's correct speaker time."""
import hashlib
import json
from pathlib import Path

import numpy as np
from pyannote.core import Segment,Timeline
from pyannote.database.util import load_rttm
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
legacy_file=root/'docs/pyannote-v3-MSDWILD.rttm'
eval_file=root/'docs/pyannote-v3-MSDWILD.eval'
legacy=load_rttm(legacy_file)
rows=json.loads((root/'data/diarization-benchmarks/msdwild/manifest.json').read_text())
regions={r['uid']:r for r in json.loads((base/'evidence/inputs/community-msdwild-regions.json').read_text())['rows']}
table={a[0]:list(map(float,a[1:])) for line in eval_file.read_text().splitlines() if (a:=line.split()) and a[0] in legacy}
result=[]
for row in rows:
    uid=row['uid']
    observed=regions[uid]['scores']['legacy_audio']
    target=table[uid][2]
    if abs(observed['correct']-target)<.04:continue
    full=Timeline([Segment(0,sf.info(row['file']).duration)],uri=uid)
    ref=load_rttm(row['ref'])[uid].crop(full)
    hyp=legacy[uid].crop(full)
    # Merge multiple intervals of one label before co-occurrence counting.
    ref=ref.support();hyp=hyp.support()
    matrix=ref*hyp
    if max(matrix.shape)>8 or min(matrix.shape)>6:continue
    candidates={0:{0.0}}
    for overlaps in matrix:
        following={mask:sums.copy() for mask,sums in candidates.items()}
        for mask,sums in candidates.items():
            for j,v in enumerate(overlaps):
                if mask&(1<<j) or v==0:continue
                output=following.setdefault(mask|(1<<j),set())
                output.update(round(s+float(v),8) for s in sums)
        candidates=following
    times={s for sums in candidates.values() for s in sums}
    nearest=min(times,key=lambda s:abs(s-target))
    known=min(abs(s-observed['correct']) for s in times)
    # Rounded RTTM starts and durations can shift one interval by at most
    # 1.5 ms of symmetric difference, plus 5 ms for printed evaluation time.
    turns=len(list(legacy[uid].itertracks()))+len(list(load_rttm(row['ref'])[uid].itertracks()))
    bound=.005+abs(observed['total']-table[uid][1])+.0015*turns
    result.append(dict(uri=uid,reference_speakers=matrix.shape[0],hypothesis_speakers=matrix.shape[1],
        released_correct_seconds=target,local_correct_seconds=observed['correct'],nearest_possible_correct_seconds=nearest,
        absolute_gap_seconds=abs(nearest-target),rounding_and_uem_bound_seconds=bound,
        local_nearest_gap_seconds=known,assignments_distinct_correct_times=len(times),total_reference_speaker_seconds=observed['total'],
        irreconcilable_under_tested_assumptions=(abs(nearest-target)>bound and known<.02)))
result.sort(key=lambda r:r['absolute_gap_seconds'],reverse=True)
report=dict(legacy_rttm_sha256=hashlib.sha256(legacy_file.read_bytes()).hexdigest(),legacy_report_sha256=hashlib.sha256(eval_file.read_bytes()).hexdigest(),
    total_files=len(rows),analyzed=len(result),rounding_bound_exceeded=sum(r['irreconcilable_under_tested_assumptions'] for r in result),
    method='All partial injective assignments for small speaker inventories where published correct time differs by at least 40 ms. Full-waveform reference total agrees with report to its stated precision.',
    files=result)
(base/'evidence/inputs/community-msdwild-assignments.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['analyzed'],report['rounding_bound_exceeded'],result[:2],flush=True)
