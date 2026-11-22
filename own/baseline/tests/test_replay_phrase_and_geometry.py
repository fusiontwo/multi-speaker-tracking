import textgrid

from experiments.mandarin_meeting_analysis import ali_turns
from experiments.replay_phrase_attribution import classify, phrases
from experiments.replay_target_angles import distance


def test_phrase_presence_preserves_missing_wrong_and_duplicate_outputs():
    p = ("recorded", "words")
    for targets, expected in [
        ({"spk0": [p], "spk1": []}, "intended_only"),
        ({"spk0": [], "spk1": [p]}, "other_only"),
        ({"spk0": [p], "spk1": [p]}, "intended_and_other"),
        ({"spk0": [], "spk1": []}, "absent"),
    ]:
        result, slots = classify("spk0", targets, p)
        assert result == expected
        assert slots == [key for key, words in targets.items() if p in words]
    assert phrases(["a", "b", "a"], 2) == [("a", "b"), ("b", "a")]


def test_target_specific_nearest_angle_wraps_array_origin():
    angles = [325, 235, 115]
    assert distance(355, 5) == 10
    assert min(distance(angles[2], other) for other in angles[:2]) == 120
    assert distance(*angles[:2]) == 90


def test_alimeeting_original_n_tier_preserves_speaker_and_lexical_text(tmp_path):
    grid = textgrid.TextGrid(maxTime=1.0)
    tier = textgrid.IntervalTier(name="N_SPK8005", maxTime=1.0)
    tier.add(0.1, 0.8, "开会")
    grid.append(tier)
    destination = tmp_path / "meeting.TextGrid"
    grid.write(str(destination))
    assert ali_turns(destination) == [dict(speaker="N_SPK8005", start=0.1, end=0.8, text="开会")]


def test_a_decoded_phrase_can_be_unsupported_by_every_reference():
    from experiments.replay_proposed_phrases import analyze_recording
    def turn(words,start=0,end=2):
        return dict(start=start,end=end,text=words)
    record=dict(recorded_path='array',session='dialogue',asr={
        'raw':dict(segments=[]),
        'spk0':dict(segments=[turn('one two three four'),turn('five six seven eight',2,3)]),
        'spk1':dict(segments=[turn('one two three four',1,2),turn('five six seven eight',5,6)])
    })
    targets={'spk0':{'reference':'one two three four'.split()},'spk1':{'reference':[]}}
    rows=list(analyze_recording(record,targets,dict(primary_words=4,minimum_overlap_seconds=.15)))
    assert [(r['category'],r['duplicate']) for r in rows]==[
        ('intended_only',True),('unmatched',False),('another_source_only',True),('unmatched',False)]
    assert all(not r['in_raw'] for r in rows)
