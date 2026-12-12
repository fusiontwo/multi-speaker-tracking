"""Check the reconstructed arrays against the MERL and ArrayDPS authors' released waveforms."""
from itertools import permutations
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path(__file__).resolve().parents[1]
DATA = (BASE / '.artifacts/data/arraydps').resolve()


def compare(ref, reconstructed):
    ref, reconstructed = ref.astype(np.float64), reconstructed.astype(np.float64)
    gain = float(np.sum(ref * reconstructed) / np.sum(reconstructed ** 2))
    diff = ref - reconstructed
    scaled = ref - gain * reconstructed
    return dict(frames=len(ref), corr=float(np.corrcoef(ref, reconstructed)[0, 1]),
                gain=gain, max_abs_pcm16=float(np.max(np.abs(diff))), rmse_pcm16=float(np.mean(diff ** 2) ** .5),
                after_gain_rmse_pcm16=float(np.mean(scaled ** 2) ** .5))


def main():
    author = DATA / 'author-spatial'
    author_rows = json.loads((author / 'manifest.json').read_text())
    for row in author_rows:
        assert hashlib.sha256((author / row['file']).read_bytes()).hexdigest() == row['sha256']
    output = dict(author_revision='11473a599130de39069f90e99d326e3cce560686', merl_checks={}, demos=[])
    for tag in ['check-26000-octave-3', 'check-26000-matlab-1', 'check-26000-matlab-firls']:
        p = DATA / tag / 'manifest.json'
        output['merl_checks'][tag] = json.loads(p.read_text())['records'][0]['merl_control']
    for speakers, sub, folder in [(2,'demo_results','merl-2spk-first-five'), (3,'demo_results_3spk','merl-3spk-first-nine')]:
        gen = DATA / folder
        rows = json.loads((gen / 'manifest.json').read_text())['records']
        for i in range(5):
            demo_mix, sr = sf.read(author / sub / f'mixture/spatialwsj/sample_{i}.wav', dtype='int16')
            assert sr == 8000
            candidates = []
            for row in rows:
                mix = row['files']['mix']
                if mix['frames'] != len(demo_mix):
                    continue
                x, rate = sf.read(gen / mix['file'], dtype='int16')
                assert rate == sr and x.shape[1] == 8
                candidates.append((row, compare(demo_mix, x[:, 0])))
            evidence = dict(speakers=speakers, author_index=i, length=len(demo_mix))
            if candidates:
                row, match = max(candidates, key=lambda pair: pair[1]['corr'])
                evidence.update(merl_index=row['index'], merl_id=row['id'], mix=match)
                estimated = [sf.read(gen / row['files'][f's{s+1}']['file'], dtype='int16')[0][:, 0] for s in range(speakers)]
                gold = [sf.read(author / sub / f'clean/spatialwsj/sample_{i}/s{s+1}.wav', dtype='int16')[0] for s in range(speakers)]
                perms = [[compare(y, estimated[n]) for y, n in zip(gold, perm)] for perm in permutations(range(speakers))]
                evidence['reference_images'] = max(perms, key=lambda group: sum(m['corr'] for m in group))
            output['demos'].append(evidence)
    output['three_speaker_writer_probe'] = {}
    for name, folder in [('MERL integer conversion', 'merl-3spk-first-nine'), ('Octave float WAV writer', 'merl-3spk-wavwrite-control')]:
        wav, _ = sf.read(DATA / folder / '0002/mix.wav', dtype='int16')
        demo, _ = sf.read(author / 'demo_results_3spk/mixture/spatialwsj/sample_0.wav', dtype='int16')
        output['three_speaker_writer_probe'][name] = compare(demo, wav[:, 0])
    dest = BASE / 'evidence/inputs/arraydps-spatial-controls.json'
    dest.write_text(json.dumps(output, indent=2) + '\n')
    for r in output['demos']:
        print(r['speakers'], r['author_index'], r.get('merl_index'), r.get('mix',{}).get('corr'), [round(x['corr'],6) for x in r.get('reference_images',[])])


if __name__ == '__main__':
    main()
