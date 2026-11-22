import pytest
from experiments.mmau_direct_analysis import category_key


def test_official_singleton_category_has_one_group_membership():
    assert category_key('Reasoning')==category_key(['Reasoning'])=='Reasoning'
    assert category_key('Perception')=='Perception'
    with pytest.raises(ValueError,match='multiple labels'):
        category_key(['Reasoning','Perception'])
    with pytest.raises(ValueError):
        category_key([])
