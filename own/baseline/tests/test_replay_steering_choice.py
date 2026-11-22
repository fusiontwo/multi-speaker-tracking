from itertools import product

import numpy as np
import pytest

from experiments.replay_steering_choice import choose


@pytest.mark.parametrize('seed', [0, 57, 2026])
def test_integer_steering_oracle_matches_exhaustive_assignment(seed):
    rng = np.random.default_rng(seed)
    costs = rng.integers(1, 7, size=(5, 2))
    rewards = rng.integers(-3, 7, size=(5, 2))
    rewards[1] = 0
    costs[0] = [2, 2]
    rewards[0] = [3, 3]
    assignments = []
    for policy in product((-1, 0, 1), repeat=len(costs)):
        selected = [(i, j) for i, j in enumerate(policy) if j >= 0]
        assignments.append((sum(costs[i, j] for i, j in selected),
                            sum(rewards[i, j] for i, j in selected)))
    for budget in range(1 + int(costs.max(axis=1).sum())):
        selected = choose(costs, rewards, budget)
        assert len({i for i, _ in selected}) == len(selected)
        assert sum(costs[i, j] for i, j in selected) <= budget
        assert sum(rewards[i, j] for i, j in selected) == max(
            gain for fee, gain in assignments if fee <= budget)
