import numpy as np
import pytest
from baselines.mca_dcf_ds.author_vad import stitch, detect, VadState
from baselines.mca_dcf_ds.spatial_streaming import (
    StreamingAuthorVad, decisions, replay_decisions, replay_windows)


def test_decision_storage_preserves_boundary_logic_and_state():
    rng = np.random.default_rng(2026)
    state, replay = VadState(), VadState()
    for reverse in [False, True]:
        for length in [100, 713, 35]:
            mask = rng.uniform(.19, .21, (200, length))
            mask[:, 20:40] = .2
            mask[:12, 40:60] = .201
            mask[12:, 40:60] = 0
            mask[:35, 60:80] = .201
            mask[35:, 60:80] = 0
            flags = decisions(mask.T[None])[0]
            expected, state = detect(mask, state, reverse=reverse)
            actual, replay = replay_decisions(flags, replay, reverse=reverse)
            np.testing.assert_array_equal(actual, expected)
            assert state.__dict__.keys() == replay.__dict__.keys()
            for key in state.__dict__:
                np.testing.assert_array_equal(getattr(state, key), getattr(replay, key))


def test_stream_matches_original_stitch_and_storage_replay():
    rng = np.random.default_rng(2)
    masks = []
    for n in [5628, 5628, 3200]:
        x = rng.uniform(0, .025, (3, n, 200))
        x[0, 100:1600, :] += .7
        x[1, 500:2000, :63] += .25
        x[:, 260, :] = x[:, 259, :]
        masks.append(x)
    expected, segments, audit = stitch(masks, ['a', 'b'])
    stream = StreamingAuthorVad(['a', 'b'], 3)
    flags = [stream.add(x)[0] for x in masks]
    actual, actual_segments, _ = stream.finish()
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(replay_windows(flags), expected)
    assert actual_segments == segments
    for a, b in zip(audit, stream.audit):
        assert all(a[k] == b[k] for k in a)


def test_nine_slots_preserve_each_identity_and_reject_incomplete_stream():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, .02, (10, 5628, 200))
    for k in range(9):
        x[k, 100 + k * 200:250 + k * 200, :] += .8
    stream = StreamingAuthorVad([str(k) for k in range(9)], 1)
    flags, _ = stream.add(x)
    activity, segments, _ = stream.finish()
    assert {s['speaker'] for s in segments} == {str(k) for k in range(9)}
    np.testing.assert_array_equal(replay_windows([flags]), activity)
    with pytest.raises(ValueError, match='Incomplete'):
        StreamingAuthorVad(['a'], 2).finish()
