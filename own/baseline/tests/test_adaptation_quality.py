import pytest
from experiments.adaptation_prior_analysis import prior_quality, overlap_quality


def test_disjoint_purity_categories_and_mapping_are_fixed():
    reference=[dict(speaker='a',start=1.,end=5.),dict(speaker='b',start=3.,end=7.)]
    hypothesis=[dict(speaker='h',start=0.,end=8.)]
    quality=prior_quality(reference,hypothesis,[[0,8]],{'h':'a'})
    assert quality==dict(correct_solo=2.,target_present_overlap=2.,wrong_identity=2.,silence=2.,
                         total_speaker_seconds=8.,solo_precision=.25)
    # Unknown IDs cannot be rematched to a convenient reference on a segment.
    unknown=prior_quality(reference,hypothesis,[[0,8]],{})
    assert unknown['correct_solo']==0 and unknown['wrong_identity']==6
    overlap=overlap_quality(reference,[[2,4]],[[0,8]])
    assert overlap['true_positive_seconds']==1
    assert overlap['false_positive_seconds']==1
    assert overlap['false_negative_seconds']==1
    assert overlap['precision']==overlap['recall']==.5


def test_empty_overlap_has_undefined_recall_not_perfect_score():
    reference=[dict(speaker='a',start=1,end=3)]
    metric=overlap_quality(reference,[[1,2]],[[0,4]])
    assert metric['recall'] is None and metric['precision']==0
