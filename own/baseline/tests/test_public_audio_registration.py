import numpy as np

from experiments.spatialnet_author_demos import similarity, valid
from experiments.spatialnet_demo_verification import solo_segment


def test_multichannel_registration_preserves_physical_order_and_every_quarter():
    pcm = np.random.default_rng(314).normal(size=(4000,7))
    assert valid(similarity(pcm,0.39*pcm))
    assert not valid(similarity(pcm,pcm[:,[0,1,2,3,4,6,5]]))
    damaged=pcm.copy()
    damaged[1000:2000,3]*=-1
    assert not valid(similarity(pcm,damaged))
    assert not valid(similarity(pcm,-pcm))


def test_solo_enrollment_excludes_past_overlapping_intervals_and_both_guards():
    assert solo_segment(10,20,[(13,15),(10.8,12.9)],.2,2)==(15.2,17.2)
    assert solo_segment(10,12,[],.2,2) is None
    assert solo_segment(10,20,[(4,20)],.2,2) is None
    assert solo_segment(10,20,[(13,19.8)],.2,2)==(10.2,12.2)


def test_raw_transcript_comparison_uses_words_and_keeps_zero_on_tie():
    from experiments.spatialnet_transcript_consistency import decision
    assert decision(['IT','IS'],[['IT'],['IT','IS']])==(1,[1,0])
    assert decision(['ONE'],[['TWO'],[]])==(0,[1,1])
    assert decision([], [[],['A']])==(0,[0,1])
