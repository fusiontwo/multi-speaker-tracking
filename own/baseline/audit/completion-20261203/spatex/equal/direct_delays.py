"""Compare observed fixed-4 handoffs with the rendered direct-path delay separation."""
from itertools import combinations
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import OLD, dc, digest, read, torch, write


def main():
    # Retain the archived two-thread FFT implementation on one pinned CPU.
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261203)
    settings = read(dc.RUN / 'run/config.json')['test_data']
    dataset = dc.LibriSpeechTSEDataset(**settings, random_seed=20261203, return_source_components=True)
    dataset.set_epoch(0)
    coordinates = []
    native = dc.pyroomacoustics.ShoeBox.add_source

    def capture(room, location, *args, **kwargs):
        coordinates.append((room.mic_array.R.T.copy(), location.copy(), room.fs, room.c))
        return native(room, location, *args, **kwargs)

    with patch.object(dc.pyroomacoustics.ShoeBox, 'add_source', capture):
        scenes = dc.make_scenes(dataset)
    roster = read(OLD / 'roster.json')['rows']
    assert len(coordinates) == 3 * len(scenes) == 48
    rows = []
    for i, (scene, meta) in enumerate(zip(scenes, roster, strict=True)):
        mix, images = scene[:2]
        assert digest(mix) == meta['mixture_sha256']
        assert [digest(img) for img in images] == meta['full_image_sha256']
        arrivals = []
        for mics, source, rate, speed in coordinates[3*i:3*i+3]:
            assert mics.shape == (4, 3) and np.all(mics[:, 1:] == mics[0, 1:])
            assert np.all(np.diff(mics[:, 0]) > 0) and rate == 8000 and speed > 0
            source = np.asarray(source)
            distance = np.linalg.norm(mics - source, axis=1)
            reflected = source.copy()
            reflected[1] = 2*mics[0, 1] - source[1]
            np.testing.assert_allclose(np.linalg.norm(mics - reflected, axis=1), distance, atol=1e-12, rtol=0)
            arrivals.append(float((distance[-1] - distance[0]) * rate / speed))
        center = mics.mean(axis=0)
        for sign in (1, -1):
            collinear = center + [sign * 2., 0., 0.]
            distance = np.linalg.norm(mics - collinear, axis=1)
            np.testing.assert_allclose(distance[-1] - distance[0], -sign * np.ptp(mics[:, 0]), atol=1e-12)
        differences = [abs(arrivals[j] - arrivals[k]) for j, k in combinations(range(3), 2)]
        power = images[:, 0].double().square().mean(dim=1)
        leveled = images.clone()
        leveled[1] *= (power[0] / power[1]).sqrt().item()
        equal_sha = digest(((leveled[0] + leveled[1]) + leveled[2])[None])
        handoff = {}
        for model in ('85.pt', 'hold3', 'corrected'):
            record = read(HERE / f'{model}-{i:02d}-0.json')
            assert record['binding']['mix_sha'] == equal_sha
            scores = [cue['si_snr'] for cue in record['cues']]
            handoff[model] = scores[0][0] > scores[0][1] and scores[1][1] > scores[1][0]
        rows.append(dict(scene=i, equal_energy_mix_sha256=equal_sha, end_mic_lags_samples=arrivals,
                         rendered_mics_m=mics.tolist(), rendered_sources_m=[c[1] for c in coordinates[3*i:3*i+3]],
                         sound_speed_m_s=speed, sample_rate=rate, pair_gap_samples=differences[0],
                         minimum_gap_all_sources_samples=min(differences), joint=handoff))
    prior = read(HERE / 'results.json')
    for model in rows[0]['joint']:
        assert sum(r['joint'][model] for r in rows) == prior[f'{model}/all/0']['joint']
    summaries = {}
    for name, group in [('pair_at_least_one', [r for r in rows if r['pair_gap_samples'] >= 1]),
                        ('pair_below_one', [r for r in rows if r['pair_gap_samples'] < 1]),
                        ('all_pairs_at_least_one', [r for r in rows if r['minimum_gap_all_sources_samples'] >= 1])]:
        summaries[name] = dict(n=len(group), joint={m:sum(r['joint'][m] for r in group) for m in rows[0]['joint']},
                               release_success_and_repaired_failure=[r['scene'] for r in group
                                    if r['joint']['85.pt'] and not r['joint']['corrected']])
    assert not torch.cuda.is_initialized()
    write(HERE / 'direct-delays.json', dict(strata=summaries, scenes=rows))
    print(summaries)


if __name__ == '__main__':
    main()
