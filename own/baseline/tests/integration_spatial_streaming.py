"""Real cached-window parity and independent Octave nine-slot capacity check."""
from pathlib import Path
import json
import os
import subprocess
import numpy as np
from scipy.io import savemat, loadmat
from evaluation.io import digest
from baselines.mca_dcf_ds.spatial_streaming import StreamingAuthorVad, replay_windows


def main():
    out = Path('results/logs/spatial_streaming_parity').resolve()
    out.mkdir(exist_ok=False)
    real = []
    for index in [0, 5]:
        base = Path(f'results/metrics/mca_estimated_spatial_dev/{index:03d}')
        run = json.loads((base/'spatial/run.json').read_text())
        stream = StreamingAuthorVad(run['speakers'], len(run['windows']))
        flags = []
        for window in run['windows']:
            assert digest(window['path']) == window['sha256']
            with np.load(window['path']) as z:
                flags.append(stream.add(z['masks'])[0])
        actual, turns, audit = stream.finish()
        with np.load(base/'vad/activity.npz') as z:
            np.testing.assert_array_equal(actual, z['activity'])
        np.testing.assert_array_equal(actual, replay_windows(flags))
        assert turns == json.loads((base/'vad/run.json').read_text())['unrounded_segments']
        real.append(dict(index=index, windows=len(flags), frames=actual.shape[1],
                         bitwise_activity_and_replay_equal=True, unrounded_segments_equal=True,
                         source_run_sha256=digest(base/'spatial/run.json')))
    # Only the declared state-array capacity changes in this independent driver.
    source = Path('vendor/cacgmm_refinement/local/matlab').resolve()
    original = (source/'mask2rttm_egs.m').read_text()
    folder = out/'nine_slots'; folder.mkdir()
    rng = np.random.default_rng(2026)
    masks, paths = [], []
    for i, frames in enumerate([5628, 3200]):
        x = rng.uniform(0, .02, (10, frames, 200))
        for k in range(9):
            x[k, 100+k*180:250+k*180, :] += .7
        path = folder/f'{i}.mat'; savemat(path, {'cgmm_mask':x})
        masks.append(x); paths.append(str(path))
    (folder/'fixture.scp').write_text('\n'.join(paths)+'\n')
    driver = f"addpath('{source}');\nsens={{'fixture'}};\n" + original[original.index('win_len=90;'):]
    driver = driver.replace("out_rtt_dir = 'exp/cacgmm_mask/nsf-eval_mc-diarizen-SEG_90_45/mask_scp/';", f"out_rtt_dir = '{folder}/';")
    assert driver.count('for jj = 1:8') == 1
    driver = driver.replace('for jj = 1:8', 'for jj = 1:9')
    marker = '    for num_spk = 1:spkn\n        VAD_all_temp'
    driver = driver.replace(marker, f"    save('-mat7-binary','{folder}/activity.mat','VAD_all');\n"+marker)
    (folder/'driver.m').write_text(driver)
    argv = [str(Path('.octave/bin/octave').resolve()), '--no-gui', '--quiet', str(folder/'driver.m')]
    with (folder/'execution.log').open('w') as f:
        subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, 'OCTAVE_HOME':str(Path('.octave').resolve())})
    stream = StreamingAuthorVad([str(i) for i in range(9)], 2)
    flags = [stream.add(x)[0] for x in masks]
    actual, turns, _ = stream.finish()
    expected = np.stack([a.ravel() for a in loadmat(folder/'activity.mat')['VAD_all'].ravel()])
    np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(expected, replay_windows(flags))
    native = [(r[7],float(r[3]),float(r[4])) for r in
              (line.split() for line in (folder/'rttm_fix').read_text().splitlines())]
    ours = [(s['speaker'],float(f"{s['start']:.2f}"),float(f"{s['end']-s['start']:.2f}")) for s in turns]
    assert native == ours
    result = dict(real_cached_runs=real, nine_slot_octave=dict(activity_equal=True,rttm_equal=True,
        driver_sha256=digest(folder/'driver.m'), command=argv,
        numerical_change='None; only preallocated VAD state count changes from 8 to 9'),
        runner_sha256=digest(__file__),
        streaming_sha256=digest('baselines/mca_dcf_ds/spatial_streaming.py'))
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':main()
