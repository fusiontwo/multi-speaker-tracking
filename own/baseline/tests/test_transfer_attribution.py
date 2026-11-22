from experiments.voxconverse_analysis import classify_speakers


def test_solo_silence_absorption_and_undetected_overlap_are_disjoint():
    def turn(id, a, b):
        return dict(speaker=id,start=a,end=b)
    ref = [turn('A',0,10),turn('B',3,4),turn('C',10,11)]
    hyp = [turn('h',0,6)]
    scores = {r['speaker']: r for r in classify_speakers(ref,hyp,{},[[0,11]])}
    assert scores['B']['category'] == 'overlap_only'
    assert scores['A']['category'] == 'absorbed'
    assert scores['C']['category'] == 'silence'
    assert scores['A']['silent_solo_s'] == 4
    assert scores['A']['other_only_s'] == 5
    for r in scores.values():
        assert abs(r['solo_s']-r['silent_solo_s']-r['other_only_s']-r['correct_solo_s']) < 1e-10
