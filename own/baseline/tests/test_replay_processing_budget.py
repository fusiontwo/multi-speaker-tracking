from itertools import product
import numpy as np
from experiments.replay_processing_budget import knapsack,take


def test_oracle_matches_exhaustive_selection_at_every_budget():
    costs=np.array([4,5,3,2,1])
    gains=np.array([4,6,5,-2,0])
    for budget in range(17):
        actual=knapsack(costs,gains,budget)
        optimum=max(sum(v*gains) for v in map(np.array,product([0,1],repeat=5)) if sum(v*costs)<=budget)
        assert len(set(actual))==len(actual)
        assert costs[actual].sum()<=budget and gains[actual].sum()==optimum


def test_ordered_policy_can_skip_unaffordable_recordings():
    assert list(take([1,0,2],np.array([3,8,2]),5))==[0,2]
