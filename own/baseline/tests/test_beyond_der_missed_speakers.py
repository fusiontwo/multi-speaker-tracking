from evaluation.metrics import diarization
from experiments.beyond_der_missed_speakers import speaker_rows


def test_solo_errors_overlap_only_and_strict_five_percent_boundary():
    def turn(speaker, start, end):
        return dict(speaker=speaker, start=start, end=end)

    ref = [turn('A',0,10), turn('B',10,30), turn('C',25,27)]
    pred = [turn('H1',5,8), turn('H1',10,30)]
    session = dict(uem=[[0,30]], utterances=ref)

    def score(turns):
        metric = diarization(ref, turns, session['uem'])
        return {r['speaker']:r for r in speaker_rows(session, turns, metric)}

    rows = score(pred)
    assert rows['A']['fate'] == 'mixed_other_and_silent'
    assert rows['A']['solo_other_id_s'] == 3 and rows['A']['solo_silent_s'] == 7
    assert rows['B']['fate'] == 'detected' and rows['B']['recall'] == 1
    assert rows['C']['fate'] == 'overlap_only' and rows['C']['overlap_s'] == 2
    threshold = score(pred + [turn('H2',0,0.5)])['A']
    assert threshold['recall'] == .05 and not threshold['paper_miss']
