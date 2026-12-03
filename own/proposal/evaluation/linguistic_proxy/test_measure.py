import itertools
import unittest
from measure import feasible

class FeasibleTest(unittest.TestCase):
    def test_bounds_match_exhaustive_resampling(self):
        for scores in ({"A":[.1,.3,.9],"B":[.22,.42,.55],"C":[0,0,0]},
                       {"A":[.4,.4,.4],"B":[.4,.4,.4]},
                       {"A":[.9,.9,1],"B":[.1,.2,.3],"C":[.2,.3,.4]}):
            choices=[[sum(p)/2 for p in itertools.combinations(vals,2)] for vals in scores.values()]
            exhaustive=set()
            for vector in itertools.product(*choices):
                exhaustive.update(s for s,x in zip(scores,vector) if x==max(vector))
            self.assertEqual(set(feasible(scores)),exhaustive)
            permuted={s:list(reversed(arr)) for s,arr in reversed(list(scores.items()))}
            self.assertEqual(feasible(scores),feasible(permuted))
