"""Compare the author's archived two-second eval roster with newly generated physical WAVs."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import subprocess
import wave

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'src/spatex'
archive = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'
result = dict(author_commit=archive, checkpoint='85.pt', subsets={})
metric = 'reference_scale_invariant_signal_noise_ratio_i'
for subset in ('1_4ch_fixed', '3_var_match', '4_var_unmatch'):
    member = f'results/per_scene/pact_full/{subset}.csv'
    author = subprocess.check_output(['git', '-C', source, 'show', f'{archive}:{member}'])
    reported = list(csv.DictReader(io.StringIO(author.decode())))
    scorings = root/'outputs/spatex-gpu-regenerated/per_scene/seg_2s'/subset/'spatex_variable/per_sample.csv'
    fresh = {r['sample_key']: r for r in csv.DictReader(io.StringIO(scorings.read_text()))}
    signals = root/'outputs/spatex-regenerated/data/seg_2s'/subset
    assert len(reported) == len(fresh) == 500 and {r['sample_key'] for r in reported} == fresh.keys()
    rows = []
    pairs = Counter()
    for r in reported:
        other = fresh[r['sample_key']]
        uid = r['scene_id']
        assert other['scene_id'] == uid == other['sample_id'] == r['sample_id']
        original_n = int(r['n_valid_mics'])
        metadata = json.loads((signals/'meta'/(uid+'.json')).read_text())
        n = int(other['n_valid_mics'])
        assert metadata['n_valid_mics'] == n
        for role in ('mixture', 'target'):
            with wave.open(str(signals/role/(uid+'.wav'))) as audio:
                assert (audio.getframerate(), audio.getnframes(), audio.getnchannels()) == (8000, 16000, n)
        pairs[original_n, n] += 1
        rows.append(dict(scene=uid, author_mics=original_n, physical_mics=n))
    result['subsets'][subset] = dict(author_file=member, author_csv_sha256=hashlib.sha256(author).hexdigest(),
                                     raw_run_csv_sha256=hashlib.sha256(scorings.read_bytes()).hexdigest(),
                                     scenes=len(rows), different_microphone_count=sum(c for (a,b),c in pairs.items() if a != b),
                                     author_mean_reference_SI_SNRi=statistics.fmean(float(r[metric]) for r in reported),
                                     raw_run_mean_reference_SI_SNRi=statistics.fmean(float(r[metric]) for r in fresh.values()),
                                     channel_count_pairs=[dict(author=a, raw=b, scenes=c) for (a,b),c in sorted(pairs.items())],
                                     roster=rows)
    print(subset, result['subsets'][subset]['different_microphone_count'])
(base/'evidence/inputs/spatex-scene-channels.json').write_text(json.dumps(result,indent=2)+'\n')
