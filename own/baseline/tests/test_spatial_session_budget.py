import itertools
import numpy as np
from experiments.spatial_session_budget import oracle_selection,ordered_selection


def test_budget_oracle_matches_exhaustive_search_and_damage_constraint():
    cost=np.array([3.,4.,2.,5.]);gain=np.array([3,4,2,5]);damage=np.array([2,0,0,1])
    for budget in [0,3,5,7,14]:
        for safe in [False,True]:
            solutions=[]
            for x in itertools.product([0,1],repeat=4):
                x=np.array(x)
                if cost@x<=budget and (not safe or damage@x==0):
                    solutions.append((int(gain@x),-int(damage@x),-float(cost@x)))
            selected=oracle_selection(cost,gain,damage,budget,safe)
            assert (int(gain[selected].sum()),-int(damage[selected].sum()),-float(cost[selected].sum()))==max(solutions)
    assert ordered_selection([0,1,2,3],cost,5)==[0,2]
