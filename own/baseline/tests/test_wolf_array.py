import numpy as np
import soundfile as sf
from evaluation.datasets import wolf
from evaluation.io import load_audio
from experiments.wolf_spatial import descriptors


def test_wolf_requires_eight_equal_mono_files_and_preserves_number_order(tmp_path):
    root=tmp_path/'wolf_9'/'audio'
    root.mkdir(parents=True)
    samples=np.random.default_rng(5).normal(0,.01,(48000,8)).astype('float32')
    for i,x in enumerate(samples.T,1):
        sf.write(root/f'wolf_9_array{i}.wav',x,48000,subtype='FLOAT')
    session=next(wolf(tmp_path,[]))
    array=next(r for r in session['recordings'] if r['recording']=='central_array_1_to_8')
    data,sr=load_audio(array,channels=[7,0,3])
    assert sr==48000
    np.testing.assert_array_equal(data,samples[:,[7,0,3]])
    (root/'wolf_9_array1.wav').unlink()
    assert all(r['channels']==1 for r in next(wolf(tmp_path,[]))['recordings'])


def test_identical_channels_have_unit_phase_and_covariance_concentration():
    channel=np.random.default_rng(4).normal(size=48000)
    features=descriptors(np.repeat(channel[:,None],8,axis=1))
    assert len(features)==28
    for row in features:
        assert np.isclose(row['IPD_concentration'],1)
        assert np.isclose(row['SCM_top_fraction'],1)
        assert row['GCC_PHAT_peak_lag_samples']==0 and row['ILD_dB']==0
