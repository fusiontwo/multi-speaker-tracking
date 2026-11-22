import numpy as np
import torch

from evaluation.libricss_original_asr import Features, module, score_grid, word_error


def test_original_feature_matches_scalar_window_fft_and_cmn():
    # Independent explicit framing catches sample-origin/padding/preemphasis drift.
    wave = np.random.default_rng(8).normal(0, .01, 16481).astype(np.float32)
    dataset = Features([dict(decode_id='u')], lambda _:wave)
    feature, key = dataset[0]
    x = wave[1:]-.96*wave[:-1]
    n = int(np.ceil((len(x)-400)/160))+1
    frames = np.zeros((n, 400), np.float64)
    for i in range(n):
        part = x[i*160:i*160+400]
        frames[i, :len(part)] = part
    # Author stft_hakan casts FFT to complex64 before power.
    spectrum = np.fft.fft(frames*np.hamming(400), n=512).astype(np.complex64)[:, :257]
    mel = dataset.author.mel80_window
    sums = mel.sum(0); sums[sums == 0] = -1
    matrix = mel.dot(np.diag(1/sums)).T
    expected = np.log((abs(spectrum)**2).dot(matrix*32768**2)+1)
    expected -= expected.mean(0, keepdims=True)
    assert key == ['u'] and feature.shape == expected.shape
    np.testing.assert_allclose(feature, expected, atol=2e-5, rtol=2e-5)


def test_original_unpacked_bilstm_retains_padding_dependence():
    source = module('test_original_libricss_lstm', 'models/lstm.py')
    torch.manual_seed(9)
    model = source.NnetAM(source.LSTMStack(80, 8, 3, 0, True), 16, 5).eval()
    value = torch.randn(1, 7, 80)
    with torch.no_grad():
        a = model(value)
        b = model(torch.nn.functional.pad(value, (0,0,0,6)))[:, :7]
    assert not torch.allclose(a,b)


def test_exact_ids_stream_oracle_and_independent_parameter_scores():
    rows = [dict(utterance_id='meeting_utterance_1', reference=['A','B']),
        dict(utterance_id='meeting_utterance_10', reference=['C'])]
    one = dict(lmwt=7, word_insertion_penalty=0., hypotheses={
        'meeting_utterance_1_0':['A'], 'meeting_utterance_1_1':[],
        'meeting_utterance_10_0':['WRONG'], 'meeting_utterance_10_1':['C']})
    two = dict(lmwt=8, word_insertion_penalty=0., hypotheses={
        'meeting_utterance_1_0':['A','B'], 'meeting_utterance_1_1':[],
        'meeting_utterance_10_0':['C'], 'meeting_utterance_10_1':['WRONG']})
    scored = score_grid(rows,[one,two],2)
    assert [r['word_errors'] for r in scored] == [1,0]
    assert scored[1]['author_cumulative_selection_score'] == 1/6
    assert scored[0]['utterances'][1]['oracle_stream'] == 1
    assert word_error(['A','B'], ['B','C']) == 2
