"""Replay circular errors and full native decisions from the held-out room predictions."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
audit = json.loads((HERE/'phase-room-readout.json').read_bytes())
saved = HERE/'phase-room-readout-predictions.npz'
assert hashlib.sha256(saved.read_bytes()).hexdigest() == audit['row_sha256']
previous = HERE/'phase-fixed-clips-predictions.npz'
prior_record = json.loads((HERE/'phase-fixed-clips.json').read_bytes())
assert hashlib.sha256(previous.read_bytes()).hexdigest() == prior_record['row_sha256']


def errors(pred, valid_truth):
    return np.minimum.reduce([abs(pred-valid_truth+offset) for offset in (-360,0,360)])


def check(angles, truth, expected):
    selected = np.isfinite(truth)
    deviation = errors(angles[selected],truth[selected])
    assert len(deviation) == expected['n'] and int((deviation <= 10).sum()) == expected['hits10']
    np.testing.assert_allclose(deviation.mean(),expected['mae'],atol=1e-10,rtol=0)


with np.load(saved,allow_pickle=False) as values, np.load(previous,allow_pickle=False) as control:
    for panel, raw in audit['raw_phase'].items():
        truth = values[f'{panel}/truth']
        np.testing.assert_array_equal(truth,control[f'{panel}__truth'][:,0])
        check(values[f'{panel}/phase'],truth,raw)
        active = np.isfinite(truth)
        for model,groups in audit['readouts'].items():
            for layer,results in groups.items():
                fit,shuffled = values[f'{panel}/{model}/{layer}'].T
                check(fit,truth,results[panel]['fit'])
                check(shuffled,truth,results[panel]['shuffled'])
            for route,results in audit['native_head_replacement'][model][panel].items():
                decisions = values[f'{panel}/{model}/{route}_decisions']
                if route == 'native' and model in ('healthy','released'):
                    archive_model = 'parent' if model=='healthy' else 'released'
                    np.testing.assert_array_equal(decisions,control[f'{panel}__{archive_model}'])
                force,full = decisions.astype('i4').T
                emit = full[active] != 37
                e = errors(force[active]*10.-180,truth[active])
                assert int((emit & (e<=10)).sum()) == results['full_hits10']
                assert int(emit.sum()) == results['emitted']
                assert int((full[~active] == 37).sum()) == results['correct_silence']
                np.testing.assert_allclose(e.mean(),results['mae'],rtol=0,atol=1e-10)
print('Verified all four room panels, including 2,048 native decision pairs from the previous execution.')
