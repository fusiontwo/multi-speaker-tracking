from itertools import product

import numpy as np
import pytest
from rapidfuzz.distance import Levenshtein

from scripts.bound_libricss_reassignment import SCALE, certificate, optional_edits, verify_cost


@pytest.mark.parametrize("chunks", [([1, 1], [], [3], [2]), ([], [], []), ([3], [2, 1], [1], [2])])
def test_certificate_against_exhaustive_assignment(chunks):
    refs = [np.array([1, 2]), np.array([3, 1])]
    inputs = [np.array(c, dtype=np.int64) for c in chunks]
    opt = min(sum(Levenshtein.distance(ref, [w for k,c in enumerate(chunks) if assignment[k]==s for w in c])
                  for s,ref in enumerate(refs)) for assignment in product(range(2), repeat=len(chunks)))
    proof = certificate(refs, inputs, opt)
    assert 0 <= proof["minimum_integer_errors"] <= opt
    prices = np.array([(-1)**i * (i+2) for i in range(len(inputs))])
    for ref in refs:
        expected = min(SCALE*Levenshtein.distance(ref, [w for k,c in enumerate(chunks) if take[k] for w in c]) +
                       sum(prices[k] for k, flag in enumerate(take) if flag) for take in product((0,1),repeat=len(inputs)))
        cost, chosen = optional_edits(ref, np.concatenate(inputs), np.cumsum(list(map(len,inputs))), prices)
        sequence = [w for k,c in enumerate(chunks) if chosen[k] for w in c]
        assert cost == expected == verify_cost(ref, inputs, prices)
        assert SCALE*Levenshtein.distance(ref, sequence) + chosen @ prices == cost
