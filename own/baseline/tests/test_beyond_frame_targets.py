import math

import pytest
import torch

from baselines.beyond_der.data import targets
from scripts.verify_beyond_frame_targets import original_targets


@pytest.mark.parametrize("offset,frames", [(0.,0), (0.,24), (1067.4213125,45)])
def test_overlaps_crops_and_float32_frame_boundaries(offset, frames):
    centre = float((torch.tensor(7.) + .5) * .01 + offset)
    turns = [
        ("a", offset - 6, offset + .075),
        ("a", centre, offset + .23),
        ("b", offset + .041, math.nextafter(centre, math.inf)),
        ("a", offset + .12, float("nan")),
        ("c", centre, centre),
        ("d", offset + .1, offset + .03),
        ("b", offset + .07, offset + .09),
    ]
    utterances = [dict(speaker=s,start=a,end=b) for s,a,b in turns]
    expected, ordered = original_targets(utterances,frames,offset)
    actual, speakers = targets(utterances,frames,offset)
    assert ordered == speakers
    assert torch.equal(expected,actual)
