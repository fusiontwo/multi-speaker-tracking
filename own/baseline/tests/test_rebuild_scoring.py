"""Regression checks for paired event scoring and fixed identity by overlap."""

import pytest
from evaluation.rebuild.score import interval_ratio, score_activity


def test_paired_ratio_weights_duration_and_resamples_whole_meetings():
    result = interval_ratio(
        [{"diff": -1, "den": 1}, {"diff": 3, "den": 9}], "diff", "den"
    )
    assert result["estimate"] == pytest.approx(0.2)
    assert result["ci95"] == pytest.approx([-1, 1 / 3])
    assert result["n"] == 2


def test_reappearing_speaker_is_scored_with_one_recording_wide_identity():
    def turn(start, end, speaker):
        return {"start": start, "end": end, "speaker": speaker}

    ref = dict(
        duration=70,
        uem=[[0, 70]],
        reference=[turn(0, 15, "a"), turn(8, 15, "b"), turn(55, 57, "a")],
    )
    pred = dict(
        input_seconds=70,
        inference_seconds=1,
        peak_cuda_allocated_bytes=0,
        peak_rss_kib=1,
        segments=[turn(0, 15, "x"), turn(8, 15, "y"), turn(55, 57, "y")],
    )
    row = score_activity(ref, pred)
    assert row["reappearance_events"] == 1
    assert row["reappearance_misses"] == 1
    assert row["all_errors"] == pytest.approx(2.0)
    assert row["2_errors"] == 0


def test_room_bootstrap_preserves_unequal_meeting_weights():
    from evaluation.rebuild.evidence_scores import paired

    rows = [
        {"room": "x", "bits": 4, "count": 10},
        {"room": "x", "bits": -2, "count": 10},
        {"room": "y", "bits": 3, "count": 5},
    ]
    score = paired(rows, lambda r: r["bits"], lambda r: r["count"], "room")
    assert score["estimate"] == pytest.approx(0.2)
    assert score["ci95"] == pytest.approx([0.1, 0.6])
    assert score["n"] == 2


def test_clock_lag_direction_uses_headset_as_reference():
    import numpy as np
    from evaluation.rebuild.chime_continuous import sync_pair

    y = np.random.default_rng(0).standard_normal(9600)
    x = np.roll(y, 23)
    assert sync_pair(y, x)["lag_samples"] == 23
    assert sync_pair(x, y)["lag_samples"] == -23


def test_mandarin_scoring_excludes_corpus_pause_markup():
    from evaluation.rebuild.mandarin import characters

    rows = [
        dict(start=0, speaker="A", text="你好<sil>！ (laughs)[event]<ovl>"),
        dict(start=1, speaker="A", text="Ａ<%>，SIL"),
        dict(start=2, speaker="B", text="<$>"),
    ]
    assert characters(rows) == {"A": "你 好 a s i l", "B": ""}


def test_word_recovery_keeps_reference_hits_when_a_stream_inserts_a_word():
    from evaluation.rebuild.word_recovery import align

    hits, insertions = align(
        {"a": "one two", "b": "three"}, {"x": "three", "y": "one extra two"}
    )
    assert hits == {("a", 0), ("a", 1), ("b", 0)}
    assert insertions == 1


def test_spatial_branch_failure_remains_in_the_registered_denominator():
    from evaluation.rebuild.spatial_identity_score import corpus_scores

    def outcome(errors, failed):
        return dict(
            all_errors=errors,
            all_ref=10,
            failure="failed" if failed else None,
            empty_output=failed,
            implementation="original",
            seconds=1,
            duration=10,
            rss_kib=32,
            miss_seconds=errors,
            false_alarm_seconds=0,
            confusion_seconds=0,
        )

    success = outcome(0, False)
    data = {
        "a": dict(mono=success, spatial=success, joint=success),
        "b": dict(mono=success, spatial=success, joint=outcome(10, True)),
    }
    result = corpus_scores(data, True)
    assert result["joint"]["der"]["estimate"] == 0.5
    assert result["joint_minus_spatial_all"]["n"] == 2
    assert result["joint_minus_spatial_paired_success"]["n"] == 1


def test_notsofar_event_markup_is_not_a_spoken_word():
    from evaluation.asr import without_markup
    from evaluation.rebuild.score import tokens

    phrase = '<ST/> um <PName>Ada</PName> <filllaugh/> yes <unknown/>'
    assert tokens(phrase) == 'um ada yes'
    assert without_markup('<fill/>').strip() == ''


def test_online_identity_deadline_uses_arrival_of_eighth_frame_and_keeps_misses():
    from evaluation.rebuild.stream_identity import onset_events

    trace = {
        "frame_seconds": 0.01,
        "active_frame_ranges": {"0": [[0, 100], [3101, 3108]]},
        "blocks": [
            {"first": 0, "end": 5, "ready": 1.1},
            {"first": 5, "end": 6000, "ready": 60.0},
        ],
    }
    reference = [
        {"start": 0, "end": 1, "speaker": "a"},
        {"start": 31, "end": 32, "speaker": "a"},
        {"start": 59, "end": 60, "speaker": "a"},
    ]
    events, _ = onset_events(trace, reference, [[0, 60]], 60)
    assert [(e["kind"], e["delay"]) for e in events] == [
        ("first", 60.0),
        ("long_return", None),
    ]


def test_spatial_prefix_replay_retains_every_original_tuple_in_order():
    import itertools
    import numpy as np
    from evaluation.rebuild.spatial_search_equivalent import consistent_prefixes

    pairs = list(itertools.combinations(range(4), 2))
    rng = np.random.default_rng(20261124)
    peaks = [[0, 1] for _ in pairs]
    for step in (0.1, 0.5):
        levels = rng.integers(-6, 7, size=(2, 4, 4)).astype(float) * step
        positions = np.array([0., step, 0.5, -0.5])
        for i, j in pairs:
            levels[0, i, j] = positions[j] - positions[i]

        def kept(choice):
            delays = np.zeros((4, 4))
            for index, (i, j) in enumerate(pairs):
                delays[i,j] = levels[choice[index], i, j]
                delays[j,i] = -delays[i,j]
            return all(abs(delays[m,j] + delays[i,m] - delays[i,j]) <= 1.
                       for i,j in pairs for m in range(4) if m not in (i,j))

        brute = [v for v in itertools.product(*peaks) if kept(v)]
        pruned = [v for v in consistent_prefixes(peaks, levels, pairs, 1.) if kept(v)]
        assert brute and brute == pruned
