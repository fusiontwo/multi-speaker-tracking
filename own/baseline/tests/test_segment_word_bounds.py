import pytest
from evaluation.segment_word_bounds import exact_status


def seg(a,b,text):
    return dict(start=a,end=b,text=text)


def test_crossing_both_keeps_order():
    s=[seg(0,5,'early hello new world late')]
    assert exact_status(s,1,4,['hello','new','world'])=='uncertain'
    assert exact_status(s,1,4,['hello','world'])=='impossible'


def test_opposite_boundaries_with_obligatory_words():
    s=[seg(0,2,'extra I'),seg(2,3,'said'),seg(3,6,'yes indeed')]
    assert exact_status(s,1,4,['i','said','yes'])=='uncertain'
    assert exact_status(s,1,4,['i','yes'])=='impossible'
    assert exact_status(s,2,3,['said'])=='certain'
    assert exact_status(s,2,3,['extra'])=='impossible'


def test_absence_and_overlapping_segments():
    assert exact_status([],0,1,[])=='certain'
    assert exact_status([],0,1,['hello'])=='impossible'
    with pytest.raises(ValueError):
        exact_status([seg(0,2,'a'),seg(1,3,'b')],0,1,['a'])
