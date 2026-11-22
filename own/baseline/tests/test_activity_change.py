import pytest
from evaluation.activity_change import identity_activity_ledger


def turn(s,a,b):return dict(speaker=s,start=a,end=b)


def test_activity_partitions_preserve_overlap_and_fixed_identity_damage():
    ref=[turn('a',0,2),turn('b',1,3)]
    before=[turn('1',0,2),turn('1',.5,1.5),turn('2',2,3)]
    after=[turn('1',1,2),turn('2',1,3),turn('2',3,4),turn('3',0,1)]
    out=identity_activity_ledger(ref,before,after,[[0,4]],{'1':'a','2':'b'})
    assert out['gained_correct_seconds']==1
    assert out['lost_correct_seconds']==1
    assert out['stages']['before']['correct_identity_seconds']==3
    assert out['stages']['after']['correct_identity_seconds']==3
    assert out['stages']['after']['predicted_during_reference_silence_seconds']==1
    assert out['stages']['after']['unassigned_identity_during_reference_speech_seconds']==1
    assert out['stages']['after']['wrong_mapped_identity_during_reference_speech_seconds']==0


def test_swapped_identity_is_not_repaired_and_uem_is_respected():
    ref=[turn('a',0,1),turn('b',1,2)]
    before=[turn('1',0,1),turn('2',1,2)]
    after=[turn('2',0,1),turn('1',1,3)]
    out=identity_activity_ledger(ref,before,after,[[0,2]],{'1':'a','2':'b'})
    assert out['lost_correct_seconds']==2
    assert out['stages']['after']['wrong_mapped_identity_during_reference_speech_seconds']==2
    assert out['stages']['after']['predicted_during_reference_silence_seconds']==0
    with pytest.raises(ValueError,match='Injective'):
        identity_activity_ledger(ref,before,after,[[0,2]],{'1':'a','2':'a'})


def test_frozen_reference_mapping_handles_a_disappeared_hypothesis():
    from evaluation.records import attach_prediction
    ref=dict(speaker='a',start=0.,end=1.,duration=1.,utterance_id='u')
    session=dict(dataset='fixture',session='s',split='dev',leakage_group='s',
                 utterances=[ref],uem=[[0.,1.]])
    rows=attach_prediction(session,'r','test',[],dict(scored_uem=[[0.,1.]],mapping={'removed':'a'}))
    assert rows[0]['mapped_activity_recall']==0
    assert rows[0]['speaker_level_miss']
