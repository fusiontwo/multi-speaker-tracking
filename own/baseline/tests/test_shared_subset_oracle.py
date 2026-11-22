import numpy as np
import pandas as pd
from experiments.speaker_channel_budget import actions
from experiments.speaker_channel_choice import history_choice


def test_history_uses_only_closed_turns_of_the_same_speaker():
    frame=pd.DataFrame(dict(utterance_id=list(range(5)),session=['a']*5,ground_truth_speaker=['s','s','s','s','other'],
                            start=[0.,1.,2.,5.,6.],end=[4.,2.,3.,6.,7.],initial_miss=[True]*5))
    gain=np.eye(4,dtype=bool)[[3,1,2,0,3]]
    loss=np.zeros_like(gain)
    assert history_choice(frame,gain,loss,3).tolist()==[3,3,1,1,3]


def test_shared_subset_charges_once_but_can_bypass_a_bad_speaker():
    records=[]
    for i,speaker in enumerate(['a','a','b']):
        for j,action in enumerate(['channel2','channel4','channel7']):
            records.append(dict(utterance_id=i,action=action,ground_truth_speaker=speaker,
                                recovery_success=(i,j) in [(0,0),(1,1)],
                                damaged_previous_activity=i==2))
    group=pd.DataFrame(records)
    speaker=actions(group,'recording_speaker')[2]
    turn=actions(group,'utterance')[2]
    assert speaker==(1,0,[1,2])
    assert turn==(2,0,[1,2])
