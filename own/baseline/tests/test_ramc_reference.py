import pytest
from experiments.ramc_analysis import rttm_turns


def test_author_duration_rounding_and_event_rows(tmp_path):
    src=tmp_path/'original.txt'
    src.write_text('[1.000,1.236]\tS1\tF\t[*]\n(1.10,1.20)\tS2\tM\t你好\n')
    out=rttm_turns(src)
    assert [r['speaker'] for r in out]==['S1','S2']
    assert out[0]['text']=='[*]'
    assert out[0]['duration']==.24
    src.write_text('[2,1]\tS1\tF\tword\n')
    with pytest.raises(ValueError):rttm_turns(src)
