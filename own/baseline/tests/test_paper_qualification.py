import numpy as np
import pytest

from experiments.paper_spatial_scores import edits, summarize
from experiments.spatialnet_paper_streams import select_energy
from experiments.paper_mca_scores import aggregate


def test_selection_depends_only_on_estimated_waveforms():
    y=np.array([[0,1,-1],[2,0,-2]],dtype=np.float32)
    assert select_energy(y)==(1,[2.,8.])
    assert select_energy(y[::-1])[0]==0
    assert select_energy(-y)[0]==1
    assert select_energy(y[[1,1]])[0]==0
    with pytest.raises(ValueError):
        select_energy(np.array([[np.nan],[1.]]))


def test_edit_orientation_and_parent_pairing():
    assert edits(['A'],['B','A'])==[1,0,0]
    assert edits(['A','B'],['B'])==[0,1,0]
    assert edits(['A'],['B'])==[0,0,1]
    sample=[dict(parent=p,recording=p,words=2,edits={'raw':[0,0,1],'10000_energy':[0,0,0]},
                 slots={'2100':[1,1],'10000':[0,1]}) for p in ('x','y')]
    s=summarize(sample)
    assert s['paired_raw_gain_CI95']['10000_energy']==[.5,.5]
    assert s['oracle_slot_disagreements']=={'2100':0,'10000':2}


def test_meeting_weighting_and_insertions_do_not_count_pairs():
    def row(n,raw,separated):
        r=dict(ref_words=n,ref_speakers=2,unenrolled_ref_speakers=1,crops=2,gain_pp=100*(raw-separated)/n)
        for arm,e in [('raw',raw),('separated',separated)]:
            r.update({arm+'_'+k:v for k,v in dict(errors=e,insertions=e,deletions=0,substitutions=0,tcpWER=e/n,
                duplicate_pairs=3,insertions_in_duplicate_pairs=1,speakers_no_correct_word=1,reference_supported_other_speaker_copies=0).items()})
        return r
    s=aggregate([row(10,8,6),row(90,18,20)])
    assert s['raw']['pooled']==s['separated']['pooled']==.26
    assert s['raw']['macro']==.5 and s['improved']==1
    assert s['separated']['duplicate_pairs']==6 and s['separated']['insertions_in_duplicate_pairs']==2
