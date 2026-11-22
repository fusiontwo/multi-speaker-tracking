import numpy as np
from experiments.beyond_der_ami_concurrency import atom_counts


def test_concurrent_false_alarm_speaker_time_with_disjoint_uem_and_same_id_overlap():
    def turn(speaker,start,end):
        return dict(speaker=speaker,start=start,end=end)
    ref=[turn('A',0,3),turn('A',.5,1.5),turn('B',3,5)]
    hyp=[turn('x',0,2),turn('y',1,2),turn('x',3,5),turn('x',5,6)]
    totals=atom_counts(ref,hyp,[[0,2],[3,6]],{'x':'A','y':'B'})
    # wall, reference speaker time, miss, extra speakers, identity confusion
    np.testing.assert_allclose(totals[1,2],[1,1,0,1,0])
    np.testing.assert_allclose(totals[0,1],[1,0,0,1,0])
    np.testing.assert_allclose(totals[1,1],[3,3,0,0,2])
