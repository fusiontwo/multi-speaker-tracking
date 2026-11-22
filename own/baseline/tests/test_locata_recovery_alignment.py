import numpy as np
import pytest
from experiments.locata_recovery_analysis import delay_from_labels,shifted
from experiments.libricss_identity_recovery import align_to_initial


def test_known_activity_registration():
    reference=np.zeros(48000,dtype=bool)
    reference[1200:7500]=True
    reference[12000:36000]=True
    delayed=np.zeros_like(reference)
    delayed[80:]=reference[:-80]
    delay,residual=delay_from_labels(reference,delayed)
    assert delay==80 and residual==0
    dry=np.zeros(48000)
    dry[12000]=1
    assert np.argmax(shifted(dry,60))==2010


def test_new_identity_does_not_gain_an_oracle_assignment():
    def seg(s,a,b):
        return dict(speaker=s,start=a,end=b)
    old=[seg('old',0,2)]
    change=[seg('new',0,2),seg('insertion',2,3)]
    pairs,mapping=align_to_initial(old,change,[[0,3]],{'old':'annotator-A'})
    assert pairs=={'new':'old'} and mapping=={'new':'annotator-A'}
