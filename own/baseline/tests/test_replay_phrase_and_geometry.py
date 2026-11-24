import textgrid

from experiments.mandarin_meeting_analysis import ali_turns
from experiments.replay_target_angles import distance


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
