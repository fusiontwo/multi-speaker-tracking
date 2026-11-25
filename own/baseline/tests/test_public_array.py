import numpy as np
import pytest

from evaluation.public_array import align, beamform, metrics, score, validate


def test_gcc_alignment_against_explicit_delays_and_edge_padding():
    base=np.random.default_rng(4).normal(0,0.1,2048).astype("float32")
    x=np.column_stack([base,np.r_[np.zeros(5),base[:-5]],np.r_[base[3:],np.zeros(3)]]).astype("float32")
    actual,lags=beamform(x,(0,1,2),12)
    assert lags==[0,5,-3]
    np.testing.assert_allclose(actual[3:-5],base[3:-5],rtol=0,atol=1e-7)
    np.testing.assert_allclose(actual[:3],2*base[:3]/3,atol=1e-7)
    np.testing.assert_allclose(actual[-5:],2*base[-5:]/3,atol=1e-7)


def test_leakage_rejected_even_across_renamed_clips():
    plan=dict(channels=3,subset_size=2,sample_rate=16000,max_lag_samples=12,rows=[
        dict(id=x,session=x,group=x,split=x,audio_sha256=x,speaker="one",source_id="same",reference="a")
        for x in ("dev","test")])
    with pytest.raises(ValueError,match="source_id"):
        validate(plan)


def test_one_microphone_candidate_keeps_the_selected_waveform():
    samples=np.random.default_rng(29).normal(size=(512,2)).astype("float32")
    validate(dict(channels=2,subset_size=1,sample_rate=16000,max_lag_samples=12,rows=[
        dict(id=x,session=x,group=x,split=x,audio_sha256=x,speaker="s",source_id=x,reference="a")
        for x in ("dev","test")]))
    out,lags=beamform(samples,(1,),12)
    assert lags==[0]
    np.testing.assert_array_equal(out,samples[:,1])


def test_oracle_pays_for_losing_views_and_word_transitions_include_insertions():
    row=dict(id="t",frames=16000,speaker="s",split="test",reference="a b c")
    views={k:dict(text=v,wall_s=1,cpu_s=.9,frontend_wall_s=.2,asr_wall_s=.8) for k,v in
           [("full","a x c y"),("1,2","a b"),("0,1","z")]}
    result=score(dict(rows=[row]),{"t":dict(views=views,read_wall_s=.1)},"0,1",["0,1","1,2"])
    assert result["test_cost"]["Dynamic Oracle"]["candidates"]==2
    assert result["metrics"]["Dynamic Oracle"]["recovered"]==1
    assert result["metrics"]["Dynamic Oracle"]["damaged"]==1
    assert result["metrics"]["Full-channel"]["insertions"]==1
    assert result["metrics"]["Best Fixed Subset"]["errors"]==3
    assert align(["a","b"],[])[0]==set()
    assert metrics({"words":2,"full_hits":2})["recovery_percent_of_full_misses"] is None
