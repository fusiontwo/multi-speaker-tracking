import itertools
import numpy as np
from experiments.spatial_channel_budget import multiple_choice_oracle,observed_pareto


def test_multiple_choice_oracle_matches_all_feasible_actions():
    cost=np.array([[2.,4.],[3.,6.],[1.,3.]])
    gain=np.array([[1,4],[3,5],[1,4]]);damage=np.array([[0,1],[0,0],[0,2]])
    for budget in [0,4,7,13]:
        for safe in [False,True]:
            feasible=[]
            for actions in itertools.product([-1,0,1],repeat=3):
                sel=[(i,j) for i,j in enumerate(actions) if j>=0]
                c=sum(cost[i,j] for i,j in sel);g=sum(gain[i,j] for i,j in sel);d=sum(damage[i,j] for i,j in sel)
                if c<=budget and (not safe or d==0):feasible.append((g,-d,-c))
            selected=multiple_choice_oracle(cost,gain,damage,budget,safe)
            assert len({i for i,j in selected})==len(selected)
            value=(sum(gain[i,j] for i,j in selected),-sum(damage[i,j] for i,j in selected),-sum(cost[i,j] for i,j in selected))
            assert value==max(feasible)


def test_observed_frontier_excludes_dominated_and_tied_cost_choices():
    rows=[dict(charged_additional_seconds=c,recovered_activity=g,damage_utterances=d)
          for c,g,d in [(0,0,0),(1,2,1),(1,3,2),(2,2,0),(3,4,0),(4,4,0)]]
    frontier=observed_pareto(rows)
    assert [(r['charged_additional_seconds'],r['recovered_activity']) for r in frontier]==[(0,0),(1,3),(3,4)]
