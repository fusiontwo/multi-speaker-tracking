"""Independent native-utility checks for the SC adapter boundary conventions."""
from pathlib import Path
import subprocess
import pytest
from baselines.mca_dcf_ds.initial_clustering import frame_range, run_recording, UTILS


def test_frame_ranges_match_original_awk_and_perl(tmp_path):
    # Probe half-frame ties, short endpoints, truncation and an invalid tail.
    cases = [(0., .025, 2), (.005, .035, 6), (.745, 2.245, 220),
             (1.5, 3., 287), (2.9, 3., 287)]
    rows = ''.join(f'u{i} old {a} {b}\n' for i,(a,b,n) in enumerate(cases))
    rounded = subprocess.check_output(['awk', '-v', 's=0.01',
        '{print $1, $2, int(($3/s)+0.5), int(($4/s)-0.5);}'], input=rows, text=True)
    scp = ''.join(f'{k} dummy.ark:1[{a}:{b}]\n' for k,_,a,b in
                  (line.split() for line in rounded.splitlines()))
    lengths = tmp_path/'lengths'
    lengths.write_text(''.join(f'u{i} {n}\n' for i,(_,_,n) in enumerate(cases)))
    native = subprocess.check_output(['perl', str(UTILS/'fix_subsegment_feats.pl'), str(lengths)], input=scp, text=True)
    actual = []
    for i,(a,b,n) in enumerate(cases):
        span = frame_range(a,b,n,.01)
        if span is not None:actual.append(f'u{i} dummy.ark:1[{span[0]}:{span[1]}]\n')
    assert ''.join(actual) == native


def test_reference_fields_cannot_enter_inference(tmp_path):
    with pytest.raises(ValueError,match='Audio-only'):
        run_recording({'utterances':[], 'speaker_count':8}, tmp_path/'run')
    assert not (tmp_path/'run').exists()
